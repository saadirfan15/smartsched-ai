"""
Stage 2a - Genetic Algorithm for soft-constraint optimisation.

Chromosome : a complete timetable, one gene per course session (gene = Placement).
Population : the CSP solution + a few CSP re-runs with shuffled value order
             (different valid timetables) + random valid mutations of those.
Fitness    : 1 / (1 + soft penalty).
Selection  : tournament selection (k = 3).
Crossover  : uniform (each gene from either parent) or day-based (genes whose
             day is in a random subset of days come from parent A, the rest
             from B), followed by REPAIR so the child has no hard clash.
Mutation   : relocate a session to another valid (slot, room) or swap two.
Elitism    : the best `elitism` chromosomes survive unchanged, so the best
             penalty never gets worse than the CSP starting point.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable

from ..constraints import Occupancy, soft_penalty
from ..csp.solver import SolverConfig, solve
from ..csp.variables import CSPModel
from ..models import Problem, Timetable
from .fitness import OptimizerResult
from .moves import Neighborhood


@dataclass
class GAConfig:
    population_size: int = 30
    generations: int = 150
    crossover_rate: float = 0.85
    mutation_rate: float = 0.4  # probability that a child is mutated
    mutation_moves: int = 3  # a mutation applies 1..mutation_moves moves
    tournament_k: int = 3
    elitism: int = 2
    crossover: str = "uniform"  # "uniform" | "day"
    csp_seeds: int = 3  # extra CSP runs with shuffled value order
    seed: int = 42
    time_limit: float | None = None  # seconds (None = run all generations)


class GeneticAlgorithm:
    def __init__(self, problem: Problem, config: GAConfig | None = None, weights: dict | None = None,
                 model: CSPModel | None = None):
        self.problem = problem
        self.cfg = config or GAConfig()
        self.weights = weights if weights is not None else problem.weights
        self.model = model or CSPModel(problem)
        self.nb = Neighborhood(problem, self.model)
        self.rng = random.Random(self.cfg.seed)
        self.evaluations = 0

    # ------------------------------------------------------------------ #
    def evaluate(self, tt: Timetable) -> float:
        self.evaluations += 1
        return soft_penalty(self.problem, tt, self.weights).total

    @staticmethod
    def fitness_of(penalty: float) -> float:
        return 1.0 / (1.0 + penalty)

    # ------------------------------------------------------------------ #
    # Initial population
    # ------------------------------------------------------------------ #
    def initial_population(self, base: Timetable) -> list[Timetable]:
        seeds = [dict(base)]
        for i in range(self.cfg.csp_seeds):
            cfg = SolverConfig(use_lcv=False, ac3_preprocess=False, shuffle_seed=self.cfg.seed + i + 1, time_limit=15)
            res = solve(self.problem, cfg)
            if res.solved:
                seeds.append(res.timetable)
        pop = [dict(s) for s in seeds][: self.cfg.population_size]
        while len(pop) < self.cfg.population_size:
            tt = dict(self.rng.choice(seeds))
            self.mutate(tt, n_moves=self.rng.randint(5, 20))
            pop.append(tt)
        return pop

    # ------------------------------------------------------------------ #
    # Operators
    # ------------------------------------------------------------------ #
    def tournament(self, pop: list[Timetable], pens: list[float]) -> Timetable:
        idx = self.rng.sample(range(len(pop)), min(self.cfg.tournament_k, len(pop)))
        return pop[min(idx, key=pens.__getitem__)]  # lowest penalty = highest fitness

    def crossover(self, a: Timetable, b: Timetable) -> Timetable:
        rng = self.rng
        if self.cfg.crossover == "day":
            days = {d for d in range(self.problem.grid.n_days) if rng.random() < 0.5}
            primary = {sid: (a[sid] if a[sid].day in days else b[sid]) for sid in a}
        else:
            primary = {sid: (a[sid] if rng.random() < 0.5 else b[sid]) for sid in a}
        alt = {sid: (b[sid] if primary[sid] == a[sid] else a[sid]) for sid in a}
        child = self.repair(primary, alt)
        return child if child is not None else dict(a)

    def repair(self, primary: Timetable, alt: Timetable) -> Timetable | None:
        """
        Turn a possibly-clashing gene mix into a valid timetable:
        1) keep every gene that fits (random order),
        2) for a clashing gene try the other parent's gene,
        3) otherwise pick a random valid placement from its domain.
        Returns None if some session cannot be placed at all.
        """
        pb, rng = self.problem, self.rng
        occ = Occupancy(pb)
        child: Timetable = {}
        order = list(primary)
        rng.shuffle(order)
        pending = []
        for sid in order:
            s = pb.session_by_id[sid]
            if occ.can_place(s, primary[sid]):
                occ.place(s, primary[sid])
                child[sid] = primary[sid]
            else:
                pending.append(sid)
        for sid in pending:
            s = pb.session_by_id[sid]
            choice = alt[sid] if occ.can_place(s, alt[sid]) else None
            if choice is None:
                options = list(self.nb.domain[sid])
                rng.shuffle(options)
                choice = next((p for p in options if occ.can_place(s, p)), None)
            if choice is None:
                return None
            occ.place(s, choice)
            child[sid] = choice
        return child

    def mutate(self, tt: Timetable, n_moves: int | None = None) -> None:
        occ = Occupancy(self.problem, tt)
        n = n_moves if n_moves is not None else self.rng.randint(1, self.cfg.mutation_moves)
        for _ in range(n):
            self.nb.random_move(tt, occ, self.rng)

    # ------------------------------------------------------------------ #
    def run(self, initial: Timetable, progress: Callable[[int, int, float], None] | None = None) -> OptimizerResult:
        cfg, rng = self.cfg, self.rng
        t0 = time.perf_counter()
        initial_penalty = self.evaluate(initial)

        pop = self.initial_population(initial)
        pens = [self.evaluate(tt) for tt in pop]
        history = []

        def record(gen: int) -> None:
            best = min(pens)
            avg = sum(pens) / len(pens)
            history.append({"generation": gen, "best_penalty": best, "avg_penalty": avg,
                            "best_fitness": self.fitness_of(best), "avg_fitness": sum(map(self.fitness_of, pens)) / len(pens)})

        record(0)
        for gen in range(1, cfg.generations + 1):
            ranked = sorted(range(len(pop)), key=pens.__getitem__)
            new_pop = [pop[i] for i in ranked[: cfg.elitism]]  # elitism
            new_pens = [pens[i] for i in ranked[: cfg.elitism]]
            while len(new_pop) < cfg.population_size:
                p1, p2 = self.tournament(pop, pens), self.tournament(pop, pens)
                child = self.crossover(p1, p2) if rng.random() < cfg.crossover_rate else dict(p1)
                if rng.random() < cfg.mutation_rate:
                    self.mutate(child)
                new_pop.append(child)
                new_pens.append(self.evaluate(child))
            pop, pens = new_pop, new_pens
            record(gen)
            if progress:
                progress(gen, cfg.generations, min(pens))
            if cfg.time_limit and time.perf_counter() - t0 > cfg.time_limit:
                break

        best_i = min(range(len(pop)), key=pens.__getitem__)
        best, best_pen = pop[best_i], pens[best_i]
        if best_pen > initial_penalty:  # cannot happen with elitism; kept as a guarantee
            best, best_pen = dict(initial), initial_penalty
        return OptimizerResult("Genetic Algorithm", best, initial_penalty, best_pen, history,
                               time.perf_counter() - t0, self.evaluations)


def genetic_algorithm(problem: Problem, initial: Timetable, config: GAConfig | None = None,
                      weights: dict | None = None, progress=None, model: CSPModel | None = None) -> OptimizerResult:
    return GeneticAlgorithm(problem, config, weights, model).run(initial, progress)

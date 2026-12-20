"""GA and SA keep every hard constraint and never end worse than the CSP solution."""
import random

import pytest

from smartsched.constraints import Occupancy, check_hard, soft_penalty
from smartsched.csp.solver import SolverConfig, solve
from smartsched.optimize import GAConfig, GeneticAlgorithm, SAConfig, genetic_algorithm, simulated_annealing
from smartsched.optimize.fitness import fitness
from smartsched.optimize.moves import Neighborhood


@pytest.fixture(scope="module")
def solved(samples):
    return {k: solve(pb, SolverConfig()).timetable for k, pb in samples.items() if k != "large"}


@pytest.mark.parametrize("size", ["small", "medium"])
def test_ga_valid_and_not_worse(samples, solved, size):
    pb, start = samples[size], solved[size]
    res = genetic_algorithm(pb, start, GAConfig(population_size=16, generations=30, csp_seeds=2, seed=1))
    assert check_hard(pb, res.timetable) == []
    assert res.final_penalty <= res.initial_penalty
    assert res.final_penalty == pytest.approx(soft_penalty(pb, res.timetable).total)
    assert len(res.history) >= 2
    bests = [h["best_penalty"] for h in res.history]
    assert all(b2 <= b1 + 1e-9 for b1, b2 in zip(bests, bests[1:])), "elitism: best never gets worse"


def test_ga_measurably_reduces_penalty(samples, solved):
    pb = samples["medium"]
    res = genetic_algorithm(pb, solved["medium"], GAConfig(population_size=20, generations=60, seed=3))
    assert res.final_penalty < 0.8 * res.initial_penalty


@pytest.mark.parametrize("size", ["small", "medium"])
def test_sa_valid_and_not_worse(samples, solved, size):
    pb, start = samples[size], solved[size]
    res = simulated_annealing(pb, start, SAConfig(iterations=1500, seed=5))
    assert check_hard(pb, res.timetable) == []
    assert res.final_penalty <= res.initial_penalty
    assert res.final_penalty < res.initial_penalty  # it should find at least one improvement


@pytest.mark.parametrize("crossover", ["uniform", "day"])
def test_crossover_repair_produces_valid_children(samples, crossover):
    pb = samples["medium"]
    a = solve(pb, SolverConfig(shuffle_seed=11, use_lcv=False)).timetable
    b = solve(pb, SolverConfig(shuffle_seed=12, use_lcv=False)).timetable
    ga = GeneticAlgorithm(pb, GAConfig(crossover=crossover, seed=9))
    for _ in range(10):
        child = ga.crossover(a, b)
        assert check_hard(pb, child) == []


def test_moves_never_break_hard_constraints(samples, solved):
    pb = samples["medium"]
    tt = dict(solved["medium"])
    occ = Occupancy(pb, tt)
    nb = Neighborhood(pb)
    rng = random.Random(0)
    for _ in range(300):
        undo = nb.random_move(tt, occ, rng, swap_prob=0.5)
        if undo and rng.random() < 0.3:
            nb.undo(tt, occ, undo)
    assert check_hard(pb, tt) == []


def test_fitness_formula_and_hard_penalty(tiny, tiny_valid):
    pen = soft_penalty(tiny, tiny_valid).total
    assert fitness(tiny, tiny_valid) == pytest.approx(1 / (1 + pen))
    from smartsched.models import Placement
    broken = {**tiny_valid, "C#1": Placement(1, 0, "R2")}
    assert fitness(tiny, broken, check_hard_constraints=True) < 0.001

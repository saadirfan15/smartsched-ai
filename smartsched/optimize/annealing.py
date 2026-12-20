"""
Stage 2b - Simulated Annealing (baseline for the GA).

Start from the CSP solution. Each iteration:
    1. propose a neighbour: one valid relocate or swap (hard constraints kept)
    2. delta = penalty(neighbour) - penalty(current)
    3. accept if delta <= 0, otherwise accept with probability exp(-delta / T)
       (worse moves are accepted often while T is high -> escapes local minima)
    4. geometric cooling: T_k = T0 * alpha^k
The best timetable ever seen is returned, so the result is never worse than the start.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Callable

from ..constraints import Occupancy, soft_penalty
from ..csp.variables import CSPModel
from ..models import Problem, Timetable
from .fitness import OptimizerResult
from .moves import Neighborhood


@dataclass
class SAConfig:
    t0: float = 5.0  # initial temperature
    alpha: float = 0.998  # cooling factor (0 < alpha < 1)
    iterations: int = 4000
    swap_prob: float = 0.3  # probability of trying a swap instead of a relocate
    seed: int = 42
    record_every: int = 10  # history granularity (iterations)


def simulated_annealing(
    problem: Problem,
    initial: Timetable,
    config: SAConfig | None = None,
    weights: dict | None = None,
    progress: Callable[[int, int, float], None] | None = None,
    model: CSPModel | None = None,
) -> OptimizerResult:
    cfg = config or SAConfig()
    w = weights if weights is not None else problem.weights
    rng = random.Random(cfg.seed)
    nb = Neighborhood(problem, model)
    t_start = time.perf_counter()

    current = dict(initial)
    occ = Occupancy(problem, current)
    cur_pen = soft_penalty(problem, current, w).total
    initial_pen = cur_pen
    best, best_pen = dict(current), cur_pen
    evaluations, accepted = 1, 0
    history = [{"iteration": 0, "current_penalty": cur_pen, "best_penalty": best_pen, "temperature": cfg.t0}]

    for k in range(1, cfg.iterations + 1):
        temp = cfg.t0 * cfg.alpha ** k  # geometric cooling
        undo = nb.random_move(current, occ, rng, cfg.swap_prob)
        if undo is not None:
            new_pen = soft_penalty(problem, current, w).total
            evaluations += 1
            delta = new_pen - cur_pen
            if delta <= 0 or (temp > 1e-12 and rng.random() < math.exp(-delta / temp)):
                cur_pen = new_pen  # accept
                accepted += 1
                if cur_pen < best_pen - 1e-9:
                    best, best_pen = dict(current), cur_pen
            else:
                nb.undo(current, occ, undo)  # reject
        if k % cfg.record_every == 0 or k == cfg.iterations:
            history.append({"iteration": k, "current_penalty": cur_pen, "best_penalty": best_pen,
                            "temperature": temp, "acceptance_rate": accepted / k})
            if progress and k % (cfg.record_every * 10) == 0:
                progress(k, cfg.iterations, best_pen)

    return OptimizerResult("Simulated Annealing", best, initial_pen, best_pen, history,
                           time.perf_counter() - t_start, evaluations)

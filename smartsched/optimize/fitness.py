"""
Fitness / objective for Stage 2 (soft-constraint optimisation).

    penalty(T) = weighted sum of soft-constraint violations   (lower is better)
                 + HARD_PENALTY x hard violations              (only if check_hard)
    fitness(T) = 1 / (1 + penalty(T))                          (higher is better, in (0, 1])

GA and SA only ever produce timetables that respect the hard constraints:
every move is checked against them, and crossover children are REPAIRED.
`check_hard=True` is a safety net that makes any infeasible timetable
unattractive anyway.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..constraints import check_hard, soft_penalty
from ..models import Problem, Timetable

HARD_PENALTY = 1000.0


def penalty(problem: Problem, tt: Timetable, weights: dict | None = None, check_hard_constraints: bool = False) -> float:
    p = soft_penalty(problem, tt, weights).total
    if check_hard_constraints:
        p += HARD_PENALTY * len(check_hard(problem, tt))
    return p


def fitness(problem: Problem, tt: Timetable, weights: dict | None = None, check_hard_constraints: bool = False) -> float:
    return 1.0 / (1.0 + penalty(problem, tt, weights, check_hard_constraints))


@dataclass
class OptimizerResult:
    name: str
    timetable: Timetable
    initial_penalty: float
    final_penalty: float
    history: list[dict] = field(default_factory=list)  # one row per generation / iteration
    time_s: float = 0.0
    evaluations: int = 0

    @property
    def improvement_pct(self) -> float:
        if self.initial_penalty <= 0:
            return 0.0
        return 100.0 * (self.initial_penalty - self.final_penalty) / self.initial_penalty

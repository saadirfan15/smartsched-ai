"""
Stage 1 - Backtracking search for a timetable satisfying ALL hard constraints.

    BACKTRACK(assignment):
        if assignment is complete: return assignment
        var    <- SELECT-UNASSIGNED-VARIABLE      (static | MRV + degree)
        for value in ORDER-DOMAIN-VALUES(var)     (natural | LCV)
            if value is consistent with assignment:
                add {var = value};  record removals
                INFERENCE: forward checking and/or MAC (AC-3)
                if no domain became empty:
                    result <- BACKTRACK(assignment);  if result: return result
                UNDO: remove {var = value}, restore pruned domains   (= backtrack)
        return failure

Every technique can be toggled with `SolverConfig` so the UI and the benchmark
can show its effect. Statistics are collected in `SolverStats`.
"""
from __future__ import annotations

import random
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from ..constraints import Occupancy
from ..models import Problem, Timetable
from .heuristics import order_domain_values, select_unassigned_variable
from .propagation import PropagationStats, ac3, forward_check, restore
from .variables import PERSON, CSPModel


@dataclass
class SolverConfig:
    use_mrv: bool = True
    use_degree: bool = True
    use_lcv: bool = True
    forward_checking: bool = True
    ac3_preprocess: bool = True
    mac: bool = False  # Maintaining Arc Consistency: AC-3 after every assignment
    time_limit: float = 60.0  # seconds
    node_limit: int | None = None
    shuffle_seed: int | None = None  # randomise value order / ties (GA population)

    @classmethod
    def plain(cls, **kw) -> "SolverConfig":
        """Chronological backtracking with no heuristics and no inference."""
        return cls(use_mrv=False, use_degree=False, use_lcv=False,
                   forward_checking=False, ac3_preprocess=False, mac=False, **kw)

    def label(self) -> str:
        parts = [n for n, on in (("MRV", self.use_mrv), ("Degree", self.use_degree), ("LCV", self.use_lcv),
                                 ("FC", self.forward_checking), ("AC-3", self.ac3_preprocess), ("MAC", self.mac)) if on]
        return " + ".join(parts) if parts else "Plain backtracking"


@dataclass
class SolverStats:
    status: str = "not run"  # solved | no_solution | timeout | node_limit
    nodes_expanded: int = 0  # assignments made
    backtracks: int = 0  # assignments undone
    consistency_checks: int = 0
    domain_reductions: int = 0  # values pruned by FC + AC-3 (preprocessing and MAC)
    fc_pruned: int = 0
    ac3_revisions: int = 0
    ac3_pruned: int = 0
    ac3_preprocess_pruned: int = 0
    time_s: float = 0.0
    variables: int = 0
    initial_domain_total: int = 0

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class AssignmentTrace:
    """How the search placed one variable (used by explain.py)."""

    order: int  # 1 = first variable assigned
    remaining_values: int  # legal values left when it was chosen (MRV's measure)
    initial_domain: int  # domain size after unary constraints
    degree: int  # unassigned teacher/section/course neighbours at that moment
    value_rank: int  # 1 = first value tried
    lcv_score: int | None  # neighbour values eliminated by the chosen value


@dataclass
class SolverResult:
    timetable: Timetable | None
    stats: SolverStats
    config: SolverConfig
    conflicts: list[str] = field(default_factory=list)
    trace: dict[str, AssignmentTrace] = field(default_factory=dict)

    @property
    def solved(self) -> bool:
        return self.timetable is not None


class _Stop(Exception):
    def __init__(self, status: str):
        self.status = status


# --------------------------------------------------------------------------- #
# Infeasibility diagnostics
# --------------------------------------------------------------------------- #
def diagnose(problem: Problem, model: CSPModel) -> list[str]:
    """
    Cheap counting arguments that PROVE there is no solution, phrased so a
    human can fix the data (e.g. "Teacher X has 14 sessions but only 12 slots").
    """
    g = problem.grid
    msgs: list[str] = []
    # Empty domains after the unary constraints
    for s in model.sessions:
        if model.initial_domains[s.id]:
            continue
        n = model.domain_notes[s.id]
        label = problem.session_label(s.id)
        if n["rooms_of_type"] == 0:
            msgs.append(f"{label}: there is no {s.type} room at all.")
        elif not n["rooms_ok"]:
            msgs.append(f"{label}: no {s.type} room has capacity >= {n['students']} students.")
        elif n["starts_available"] == 0:
            msgs.append(f"{label}: {problem.teachers[s.teacher_id].name} has no free run of "
                        f"{s.duration} consecutive period(s) in the week.")
    # Teacher workload vs availability
    need: Counter = Counter()
    sections_need: Counter = Counter()
    for s in model.sessions:
        need[s.teacher_id] += s.duration
        sections_need[s.section_id] += s.duration
    for tid, n in need.items():
        t = problem.teachers[tid]
        free = g.n_slots - len(set(t.unavailable_slots))
        if n > free:
            msgs.append(f"Teacher {t.name} has {n} periods of sessions but only {free} available slots.")
    for sid, n in sections_need.items():
        if n > g.n_slots:
            msgs.append(f"Section {problem.sections[sid].name} needs {n} periods but the week has only {g.n_slots}.")
    # Same-course sessions must be on different days
    for c in problem.courses.values():
        if c.sessions_per_week > g.n_days:
            msgs.append(f"{c.code} {c.title} has {c.sessions_per_week} sessions/week but only {g.n_days} days "
                        f"(sessions of one course may not share a day).")
    # Room-type capacity
    for rtype in {s.type for s in model.sessions}:
        demand = sum(s.duration for s in model.sessions if s.type == rtype)
        supply = sum(1 for r in problem.rooms.values() if r.type == rtype) * g.n_slots
        if demand > supply:
            msgs.append(f"{rtype.title()} sessions need {demand} room-periods but {rtype} rooms offer only {supply}.")
    return msgs


def _explain_wipeout(problem: Problem, model: CSPModel, var: str) -> str:
    s = model.session[var]
    linked = [o for o, f in model.neighbors(var).items() if f & PERSON]
    return (f"Constraint propagation emptied the domain of {problem.session_label(var)}: every (slot, room) left "
            f"clashes with sessions that share teacher {problem.teachers[s.teacher_id].name} or section "
            f"{problem.sections[s.section_id].name} ({len(linked)} linked sessions), or with its unavailable slots.")


# --------------------------------------------------------------------------- #
# The solver
# --------------------------------------------------------------------------- #
class BacktrackingSolver:
    def __init__(
        self,
        problem: Problem,
        config: SolverConfig | None = None,
        progress: Callable[[int, int, SolverStats], None] | None = None,
        model: CSPModel | None = None,
    ):
        self.problem = problem
        self.config = config or SolverConfig()
        self.progress = progress
        self.model = model or CSPModel(problem)

    # ------------------------------------------------------------------ #
    def solve(self) -> SolverResult:
        cfg, model, pb = self.config, self.model, self.problem
        stats = SolverStats(variables=len(model.var_ids))
        stats.initial_domain_total = sum(len(d) for d in model.initial_domains.values())
        result = SolverResult(None, stats, cfg)
        t0 = time.perf_counter()

        problems = diagnose(pb, model)
        if problems:
            stats.status = "no_solution"
            result.conflicts = problems
            stats.time_s = time.perf_counter() - t0
            return result

        self.domains = {v: set(d) for v, d in model.initial_domains.items()}
        self.pstats = PropagationStats()
        self.rng = random.Random(cfg.shuffle_seed) if cfg.shuffle_seed is not None else None
        self.assignment: dict[str, int] = {}
        self.unassigned = set(model.var_ids)
        self.occ = Occupancy(pb)
        self.trace: dict[str, AssignmentTrace] = {}
        self.fail_count: Counter = Counter()
        self.stats = stats
        self.deadline = t0 + cfg.time_limit if cfg.time_limit else None
        self._placement = {}

        if cfg.ac3_preprocess:
            ok, wiped = ac3(model, self.domains, self.pstats)
            stats.ac3_preprocess_pruned = self.pstats.ac3_pruned
            if not ok:
                self._finish(t0)
                stats.status = "no_solution"
                result.conflicts = [_explain_wipeout(pb, model, wiped)]
                return result

        old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(old_limit, 4 * len(model.var_ids) + 1000))
        try:
            found = self._backtrack()
            stats.status = "solved" if found else "no_solution"
        except _Stop as stop:
            found = False
            stats.status = stop.status
        finally:
            sys.setrecursionlimit(old_limit)
        self._finish(t0)

        if found:
            result.timetable = {v: self._place(val) for v, val in self.assignment.items()}
            result.trace = self.trace
        elif stats.status == "no_solution":
            worst = ", ".join(f"{pb.session_label(v)} ({n} dead ends)" for v, n in self.fail_count.most_common(3))
            result.conflicts = [
                "Search exhausted every option: no timetable satisfies all hard constraints.",
                f"Most conflicted sessions: {worst or 'n/a'}. Check their teachers' unavailable slots, "
                f"section loads and suitable rooms.",
            ]
        else:
            what = f"{cfg.time_limit:.0f} s time limit" if stats.status == "timeout" else f"{cfg.node_limit} node limit"
            result.conflicts = [f"Stopped after the {what} with {len(self.assignment)}/{len(model.var_ids)} "
                                f"sessions placed (no proof that a solution does not exist)."]
        return result

    def _finish(self, t0: float) -> None:
        s, p = self.stats, self.pstats
        s.fc_pruned, s.ac3_revisions, s.ac3_pruned = p.fc_pruned, p.ac3_revisions, p.ac3_pruned
        s.domain_reductions = p.fc_pruned + p.ac3_pruned
        s.time_s = time.perf_counter() - t0

    def _place(self, value: int):
        p = self._placement.get(value)
        if p is None:
            p = self._placement[value] = self.model.to_placement(value)
        return p

    # ------------------------------------------------------------------ #
    def _remaining(self, var: str) -> int:
        """Legal values left for `var` (MRV's measure)."""
        if self.config.forward_checking or self.config.mac:
            return len(self.domains[var])  # domains are already pruned by inference
        s = self.model.session[var]
        return sum(1 for v in self.domains[var] if self.occ.can_place(s, self._place(v)))

    def _backtrack(self) -> bool:
        if not self.unassigned:
            return True
        cfg, model, stats = self.config, self.model, self.stats
        if self.deadline and time.perf_counter() > self.deadline:
            raise _Stop("timeout")
        if cfg.node_limit and stats.nodes_expanded >= cfg.node_limit:
            raise _Stop("node_limit")

        var, remaining = select_unassigned_variable(
            model, self.unassigned, self._remaining, cfg.use_mrv, cfg.use_degree, self.rng)
        degree = model.degree(var, self.unassigned)
        values, scores = order_domain_values(model, self.domains, var, self.unassigned, cfg.use_lcv, self.rng)
        session = model.session[var]
        inference = cfg.forward_checking or cfg.mac

        for rank, value in enumerate(values, start=1):
            placement = self._place(value)
            stats.consistency_checks += 1
            if not self.occ.can_place(session, placement):
                continue  # inconsistent with the current partial assignment

            # --- assign -------------------------------------------------
            self.assignment[var] = value
            self.unassigned.discard(var)
            self.occ.place(session, placement)
            stats.nodes_expanded += 1
            self.trace[var] = AssignmentTrace(
                order=len(self.assignment), remaining_values=remaining,
                initial_domain=len(model.initial_domains[var]), degree=degree,
                value_rank=rank, lcv_score=scores[value] if scores else None)
            if self.progress and stats.nodes_expanded % 250 == 0:
                self.progress(len(self.assignment), len(model.var_ids), stats)

            # --- inference ----------------------------------------------
            removals: list = []
            ok = True
            if inference:
                others = self.domains[var] - {value}
                if others:  # the assigned variable's domain becomes {value}
                    self.domains[var] = {value}
                    removals.append((var, others))
            if cfg.forward_checking:
                ok = forward_check(model, self.domains, var, value, self.unassigned, removals, self.pstats) is None
            if ok and cfg.mac:
                arcs = [(y, var) for y in model.neighbors(var) if y in self.unassigned]
                ok, _ = ac3(model, self.domains, self.pstats, queue=arcs, removals=removals)

            if ok and self._backtrack():
                return True

            # --- undo (backtrack) ---------------------------------------
            restore(self.domains, removals)
            self.occ.remove(session, placement)
            del self.assignment[var]
            self.unassigned.add(var)
            stats.backtracks += 1

        self.fail_count[var] += 1
        return False


def solve(problem: Problem, config: SolverConfig | None = None, progress=None) -> SolverResult:
    """Convenience wrapper: build the model and run backtracking search."""
    return BacktrackingSolver(problem, config, progress).solve()

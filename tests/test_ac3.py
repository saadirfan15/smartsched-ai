"""AC-3 on small hand-made examples."""
from smartsched.csp.propagation import PropagationStats, ac3, revise
from smartsched.csp.solver import SolverConfig, solve
from smartsched.csp.variables import CSPModel
from smartsched.models import LECTURE, Course, Problem, Room, Section, Slot, Teacher, TimeGrid


def make(t2_blocked_p2: bool = False) -> Problem:
    """1 day x 2 periods, 2 rooms. A (teacher T1) and B (teacher T2) are both taken by section S1.
    T1 is unavailable in period 2, so A must be in period 1 -> AC-3 must remove period 1 from B."""
    grid = TimeGrid(days=["Mon"], period_labels=["08:00-09:30", "09:30-11:00"])
    teachers = {
        "T1": Teacher("T1", "Dr. One", 4, unavailable_slots=[Slot(0, 1)]),
        "T2": Teacher("T2", "Ms. Two", 4, unavailable_slots=[Slot(0, 1)] if t2_blocked_p2 else []),
    }
    rooms = {"R1": Room("R1", "Room-101", 50, LECTURE), "R2": Room("R2", "Room-102", 50, LECTURE)}
    sections = {"S1": Section("S1", "BSCS-6C", 40)}
    courses = {
        "A": Course("A", "CS-1", "Course A", "T1", "S1", LECTURE, 1, 1),
        "B": Course("B", "CS-2", "Course B", "T2", "S1", LECTURE, 1, 1),
    }
    return Problem("ac3", grid, teachers, rooms, sections, courses)


def periods(model, domain):
    return {model.to_placement(v).period for v in domain}


def test_unary_constraints_shape_initial_domains():
    m = CSPModel(make())
    assert periods(m, m.initial_domains["A#1"]) == {0}
    assert periods(m, m.initial_domains["B#1"]) == {0, 1}
    assert len(m.initial_domains["B#1"]) == 4  # 2 periods x 2 rooms


def test_revise_removes_unsupported_values():
    m = CSPModel(make())
    domains = {v: set(d) for v, d in m.initial_domains.items()}
    removed = revise(m, domains, "B#1", "A#1")
    assert periods(m, removed) == {0}
    assert revise(m, domains, "A#1", "B#1") == set()  # every A value has a support in B


def test_ac3_prunes_domains():
    m = CSPModel(make())
    domains = {v: set(d) for v, d in m.initial_domains.items()}
    stats = PropagationStats()
    ok, wiped = ac3(m, domains, stats)
    assert ok and wiped is None
    assert periods(m, domains["B#1"]) == {1}
    assert stats.ac3_pruned == 2 and stats.ac3_revisions >= 2


def test_ac3_detects_inconsistency():
    m = CSPModel(make(t2_blocked_p2=True))  # both A and B can only use period 1
    domains = {v: set(d) for v, d in m.initial_domains.items()}
    ok, wiped = ac3(m, domains, PropagationStats())
    assert not ok and wiped in ("A#1", "B#1")


def test_solver_reports_ac3_wipeout():
    res = solve(make(t2_blocked_p2=True), SolverConfig())
    assert res.stats.status == "no_solution"
    assert "Constraint propagation emptied the domain" in res.conflicts[0]
    # Without AC-3 the search itself must also prove it impossible
    res2 = solve(make(t2_blocked_p2=True), SolverConfig.plain())
    assert res2.stats.status == "no_solution"
    assert res2.stats.backtracks >= 1


def test_cross_check_with_python_constraint():
    """Optional: python-constraint agrees there are exactly 4 solutions (B in P2, 2x2 rooms)."""
    import itertools

    import pytest

    constraint = pytest.importorskip("constraint")
    m = CSPModel(make())
    p = constraint.Problem()
    p.addVariable("A", sorted(m.initial_domains["A#1"]))
    p.addVariable("B", sorted(m.initial_domains["B#1"]))
    p.addConstraint(lambda a, b: m.consistent("A#1", a, "B#1", b), ("A", "B"))
    brute = [x for x in itertools.product(m.initial_domains["A#1"], m.initial_domains["B#1"])
             if m.consistent("A#1", x[0], "B#1", x[1])]
    assert len(p.getSolutions()) == len(brute) == 4

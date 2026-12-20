"""Every hard constraint: one valid case and one violating case. Plus soft-penalty checks."""
import pytest

from smartsched.constraints import (
    Occupancy, check_capacity, check_hard, check_lab_consecutive, check_room_clash, check_room_type,
    check_same_course_day, check_section_clash, check_teacher_clash, check_teacher_unavailable, soft_penalty,
)
from smartsched.models import Placement


def test_valid_timetable_has_no_violations(tiny, tiny_valid):
    assert check_hard(tiny, tiny_valid) == []


@pytest.mark.parametrize(
    "checker, change",
    [
        (check_teacher_clash, {"C#1": Placement(1, 0, "R2")}),  # T1 already teaches A#1 at Tue-1
        (check_room_clash, {"C#1": Placement(1, 1, "R1")}),  # R1 already hosts B#1 at Tue-2
        (check_section_clash, {"B#1": Placement(1, 0, "R3")}),  # S1 already has A#1 at Tue-1
        (check_capacity, {"A#1": Placement(1, 0, "R2")}),  # 40 students in a 30-seat room
        (check_room_type, {"A#1": Placement(1, 0, "L1")}),  # lecture in a lab
        (check_teacher_unavailable, {"A#1": Placement(0, 0, "R1")}),  # T1 unavailable Mon-1
        (check_lab_consecutive, {"D#1": Placement(1, 5, "L1")}),  # 2-slot lab starting in the last period
        (check_same_course_day, {"A#2": Placement(1, 3, "R1")}),  # both AI Theory lectures on Tue
    ],
)
def test_each_hard_constraint_valid_and_violating(tiny, tiny_valid, checker, change):
    assert checker(tiny, tiny_valid) == [], "valid case must pass"
    broken = {**tiny_valid, **change}
    violations = checker(tiny, broken)
    assert violations, "violating case must be detected"
    assert any(set(change) & set(v.sessions) for v in violations)
    assert check_hard(tiny, broken), "check_hard must also report it"


def test_missing_session_is_reported(tiny, tiny_valid):
    partial = dict(tiny_valid)
    del partial["D#1"]
    assert any(v.constraint == "unscheduled" for v in check_hard(tiny, partial))


def test_occupancy_matches_checker(tiny, tiny_valid):
    occ = Occupancy(tiny, tiny_valid)
    c1 = tiny.session_by_id["C#1"]
    assert not occ.can_place(c1, Placement(1, 0, "R2"))  # teacher clash
    assert not occ.can_place(c1, Placement(1, 2, "R2"))  # section S2 has the lab then
    assert occ.can_place(c1, Placement(3, 0, "R2"))


def test_soft_penalty_terms(tiny, tiny_valid):
    rep = soft_penalty(tiny, tiny_valid)
    # T1 prefers Tue-1 and Wed-1: A#1, A#2 respected; C#1 (Tue-2) is not
    assert rep.counts["preferred_slots"] == 1
    assert rep.counts["section_gaps"] == 0
    assert rep.counts["late_classes"] == 0
    # R3 / R1 capacities are not > 2x for S1 (40), R2 (30) for S2 (25) neither
    assert rep.counts["room_underuse"] == 0
    assert rep.total == pytest.approx(sum(rep.breakdown.values()))


def test_soft_penalty_detects_gap_late_and_overload(tiny, tiny_valid):
    tt = {**tiny_valid, "B#1": Placement(1, 5, "R1")}  # S1: Tue-1 and Tue-6 -> 4 gaps, late class
    rep = soft_penalty(tiny, tt)
    assert rep.counts["section_gaps"] == 4
    assert rep.counts["late_classes"] == 1
    w = dict(tiny.weights, section_gaps=10)
    assert soft_penalty(tiny, tt, w).breakdown["section_gaps"] == 40  # weights are honoured

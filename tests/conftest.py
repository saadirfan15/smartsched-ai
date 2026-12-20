"""Shared fixtures: a tiny hand-made problem and the three sample datasets."""
from pathlib import Path

import pytest

from smartsched.loader import load_json
from smartsched.models import LAB, LECTURE, Course, Placement, Problem, Room, Section, Slot, Teacher, TimeGrid

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture
def tiny() -> Problem:
    """2 teachers, 4 rooms, 2 sections, 4 courses (6 sessions) on the default 5x6 grid."""
    teachers = {
        "T1": Teacher("T1", "Dr. One", 3, unavailable_slots=[Slot(0, 0)], preferred_slots=[Slot(1, 0), Slot(2, 0)]),
        "T2": Teacher("T2", "Ms. Two", 4),
    }
    rooms = {
        "R1": Room("R1", "Room-101", 50, LECTURE),
        "R2": Room("R2", "Room-102", 30, LECTURE),
        "R3": Room("R3", "Room-103", 60, LECTURE),
        "L1": Room("L1", "Lab-1", 50, LAB),
    }
    sections = {"S1": Section("S1", "BSCS-6C", 40), "S2": Section("S2", "BSCS-4B", 25)}
    courses = {
        "A": Course("A", "CS-351", "AI Theory", "T1", "S1", LECTURE, 2, 1),
        "B": Course("B", "CS-353", "DAA", "T2", "S1", LECTURE, 1, 1),
        "C": Course("C", "CS-355", "Information Security", "T1", "S2", LECTURE, 1, 1),
        "D": Course("D", "CS-351L", "AI Lab", "T2", "S2", LAB, 1, 2),
    }
    return Problem("tiny", TimeGrid(), teachers, rooms, sections, courses)


@pytest.fixture
def tiny_valid() -> dict:
    """A clash-free timetable for `tiny` (Tue = day 1, Wed = day 2)."""
    return {
        "A#1": Placement(1, 0, "R1"),
        "A#2": Placement(2, 0, "R1"),
        "B#1": Placement(1, 1, "R1"),
        "C#1": Placement(1, 1, "R2"),
        "D#1": Placement(1, 2, "L1"),
    }


@pytest.fixture(scope="session")
def samples() -> dict[str, Problem]:
    return {size: load_json(DATA / f"sample_{size}.json") for size in ("small", "medium", "large")}

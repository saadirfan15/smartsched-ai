"""
Core data model for SmartSched AI.

Vocabulary used throughout the project
--------------------------------------
* Slot       - one (day, period) cell of the weekly grid. Stored 0-based internally,
               shown 1-based to users ("Mon-1" = Monday, first period).
* Session    - ONE meeting of a course, e.g. "AI Theory - lecture 1 of 2".
               Every session is exactly one CSP *variable*.
* Placement  - the *value* given to a session: its starting slot plus the room.
               A lab with duration 2 starting at Mon-3 occupies Mon-3 and Mon-4.
* Timetable  - dict {session_id: Placement}: a (partial or complete) assignment.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

DEFAULT_DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
DEFAULT_PERIODS = [
    "08:00-09:30",
    "09:30-11:00",
    "11:00-12:30",
    "12:30-14:00",
    "14:00-15:30",
    "15:30-17:00",
]

LECTURE = "lecture"
LAB = "lab"
SESSION_TYPES = (LECTURE, LAB)


# --------------------------------------------------------------------------- #
# Time grid
# --------------------------------------------------------------------------- #
class Slot(NamedTuple):
    """A cell of the weekly grid (both fields are 0-based)."""

    day: int
    period: int


@dataclass
class TimeGrid:
    """Configurable weekly grid: `days` x `period_labels` (default 5 x 6)."""

    days: list[str] = field(default_factory=lambda: list(DEFAULT_DAYS))
    period_labels: list[str] = field(default_factory=lambda: list(DEFAULT_PERIODS))

    @property
    def n_days(self) -> int:
        return len(self.days)

    @property
    def n_periods(self) -> int:
        return len(self.period_labels)

    @property
    def n_slots(self) -> int:
        return self.n_days * self.n_periods

    def all_slots(self) -> list[Slot]:
        return [Slot(d, p) for d in range(self.n_days) for p in range(self.n_periods)]

    def index(self, slot: Slot) -> int:
        """Linear time index: Mon-1 -> 0, Mon-2 -> 1, ..., Tue-1 -> n_periods."""
        return slot.day * self.n_periods + slot.period

    def slot(self, index: int) -> Slot:
        return Slot(index // self.n_periods, index % self.n_periods)

    def short(self, slot: Slot) -> str:
        """Compact label used in files and UI, e.g. 'Mon-1'."""
        return f"{self.days[slot.day]}-{slot.period + 1}"

    def label(self, slot: Slot) -> str:
        return f"{self.days[slot.day]} P{slot.period + 1} ({self.period_labels[slot.period]})"

    def parse(self, text: str) -> Slot:
        """Inverse of `short`: 'Mon-1' -> Slot(0, 0)."""
        day_txt, period_txt = str(text).strip().split("-")
        day = [d.lower() for d in self.days].index(day_txt.strip().lower())
        period = int(period_txt) - 1
        if not 0 <= period < self.n_periods:
            raise ValueError(f"Period out of range in slot '{text}'")
        return Slot(day, period)

    def contains(self, slot: Slot) -> bool:
        return 0 <= slot.day < self.n_days and 0 <= slot.period < self.n_periods


# --------------------------------------------------------------------------- #
# Entities
# --------------------------------------------------------------------------- #
@dataclass
class Teacher:
    id: str
    name: str
    # Interpreted as "teaching periods per day" (one period = one grid cell).
    max_hours_per_day: int = 4
    unavailable_slots: list[Slot] = field(default_factory=list)
    preferred_slots: list[Slot] = field(default_factory=list)


@dataclass
class Room:
    id: str
    name: str
    capacity: int
    type: str = LECTURE  # "lecture" | "lab"


@dataclass
class Section:
    id: str
    name: str  # e.g. "BSCS-6C"
    student_count: int


@dataclass
class Course:
    id: str
    code: str
    title: str
    teacher_id: str
    section_id: str
    type: str = LECTURE  # "lecture" | "lab"
    sessions_per_week: int = 2
    duration_slots: int = 1  # a lab normally takes 2 consecutive slots


@dataclass(frozen=True)
class Session:
    """One meeting of a course = one CSP variable."""

    id: str  # "<course_id>#<k>"
    course_id: str
    index: int  # 1-based: lecture 1 of 2, ...
    of: int  # total sessions of this course per week
    teacher_id: str
    section_id: str
    type: str
    duration: int


class Placement(NamedTuple):
    """The value assigned to a session: starting slot + room."""

    day: int
    period: int
    room_id: str

    @property
    def slot(self) -> Slot:
        return Slot(self.day, self.period)

    def occupied(self, duration: int) -> list[Slot]:
        """All slots used by a session of `duration` starting here (same day, same room)."""
        return [Slot(self.day, self.period + k) for k in range(duration)]


Timetable = dict[str, Placement]


# --------------------------------------------------------------------------- #
# Soft-constraint weights (editable from the UI)
# --------------------------------------------------------------------------- #
DEFAULT_WEIGHTS: dict[str, float] = {
    "preferred_slots": 3,  # teacher preferred slot not respected (per session)
    "section_gaps": 2,  # per free period between classes of a section's day
    "teacher_overload": 5,  # per period above the teacher's max per day
    "section_overload": 3,  # per session above 4 sessions in a section's day
    "late_classes": 1,  # per session in the last period of the day
    "uneven_spread": 2,  # x std-dev of a section's daily load
    "room_underuse": 1,  # room capacity > 2x section size (per session)
}

SOFT_LABELS: dict[str, str] = {
    "preferred_slots": "Teacher preferred slots not respected",
    "section_gaps": "Gaps in a section's day",
    "teacher_overload": "Teacher exceeds max periods per day",
    "section_overload": "Section has more than 4 sessions in a day",
    "late_classes": "Classes in the last period",
    "uneven_spread": "Uneven spread of a section's weekly load",
    "room_underuse": "Room much larger than section (underused)",
}


# --------------------------------------------------------------------------- #
# Problem instance
# --------------------------------------------------------------------------- #
@dataclass
class Problem:
    """A complete scheduling instance: grid + entities + soft weights."""

    name: str = "Untitled"
    grid: TimeGrid = field(default_factory=TimeGrid)
    teachers: dict[str, Teacher] = field(default_factory=dict)
    rooms: dict[str, Room] = field(default_factory=dict)
    sections: dict[str, Section] = field(default_factory=dict)
    courses: dict[str, Course] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))

    def __post_init__(self) -> None:
        self.rebuild()

    def rebuild(self) -> None:
        """(Re)create the session list - call after editing courses."""
        self.sessions: list[Session] = []
        for course in self.courses.values():
            n = max(1, int(course.sessions_per_week))
            for k in range(1, n + 1):
                self.sessions.append(
                    Session(
                        id=f"{course.id}#{k}",
                        course_id=course.id,
                        index=k,
                        of=n,
                        teacher_id=course.teacher_id,
                        section_id=course.section_id,
                        type=course.type,
                        duration=max(1, int(course.duration_slots)),
                    )
                )
        self.session_by_id: dict[str, Session] = {s.id: s for s in self.sessions}

    # Convenience look-ups ---------------------------------------------------
    def course_of(self, session_id: str) -> Course:
        return self.courses[self.session_by_id[session_id].course_id]

    def session_label(self, session_id: str) -> str:
        s = self.session_by_id[session_id]
        c = self.courses[s.course_id]
        kind = "Lab" if s.type == LAB else "Lecture"
        return f"{c.code} {c.title} ({kind} {s.index}/{s.of})"

    def summary(self) -> dict[str, int]:
        return {
            "teachers": len(self.teachers),
            "rooms": len(self.rooms),
            "sections": len(self.sections),
            "courses": len(self.courses),
            "sessions": len(self.sessions),
            "slots": self.grid.n_slots,
        }

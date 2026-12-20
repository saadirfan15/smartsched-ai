"""
Hard and soft constraints.

HARD constraints (must hold; enforced by the CSP and preserved by GA/SA):
    H1 teacher_clash      a teacher teaches at most one session per slot
    H2 room_clash         a room hosts at most one session per slot
    H3 section_clash      a section attends at most one session per slot
    H4 capacity           room capacity >= section student count
    H5 room_type          room type matches course type (lab -> lab room)
    H6 teacher_unavailable  never schedule a teacher in an unavailable slot
    H7 lab_consecutive    a lab uses `duration` consecutive slots, same day, same room
    H8 same_course_day    two sessions of one course never fall on the same day
    (+ completeness: every session is placed, inside the grid, in a known room)

Each hard constraint is a separate function returning a list of `Violation`s,
so it can be unit-tested and shown individually in the UI.

SOFT constraints are summed into a weighted penalty (lower = better); the
weights live in `Problem.weights` and are editable on the Constraints page.
"""
from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass, field

from .models import SOFT_LABELS, Placement, Problem, Session, Slot, Timetable

MAX_SESSIONS_PER_DAY = 4  # threshold of the "section_overload" soft constraint
UNDERUSE_RATIO = 2.0  # room capacity > ratio * students -> "room_underuse"


@dataclass
class Violation:
    constraint: str
    message: str
    sessions: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Occupancy index: O(duration) clash checks, shared by CSP and optimizers
# --------------------------------------------------------------------------- #
class Occupancy:
    """
    Who / what is busy in which slot. Supports incremental place/remove, so
    the CSP (plain consistency check) and GA/SA (valid moves) can test a
    candidate placement against the binary hard constraints in O(duration).
    Unary constraints (capacity, room type, unavailability, lab fits in the day)
    are handled by the domains, not here.
    """

    def __init__(self, problem: Problem, timetable: Timetable | None = None):
        self.problem = problem
        self.teacher: dict[tuple, str] = {}  # (teacher_id, day, period) -> session id
        self.room: dict[tuple, str] = {}  # (room_id, day, period) -> session id
        self.section: dict[tuple, str] = {}  # (section_id, day, period) -> session id
        self.course_day: dict[tuple, str] = {}  # (course_id, day) -> session id
        for sid, p in (timetable or {}).items():
            self.place(problem.session_by_id[sid], p)

    def clashes(self, s: Session, p: Placement, ignore: tuple[str, ...] = ()) -> list[str]:
        """Human-readable list of hard clashes `s` would have at `p` (empty = OK)."""
        out = []
        other = self.course_day.get((s.course_id, p.day))
        if other is not None and other != s.id and other not in ignore:
            out.append(f"same_course_day:{other}")
        for k in range(s.duration):
            per = p.period + k
            for name, table, key in (
                ("teacher_clash", self.teacher, (s.teacher_id, p.day, per)),
                ("section_clash", self.section, (s.section_id, p.day, per)),
                ("room_clash", self.room, (p.room_id, p.day, per)),
            ):
                o = table.get(key)
                if o is not None and o != s.id and o not in ignore:
                    out.append(f"{name}:{o}")
        return out

    def can_place(self, s: Session, p: Placement, ignore: tuple[str, ...] = ()) -> bool:
        other = self.course_day.get((s.course_id, p.day))
        if other is not None and other != s.id and other not in ignore:
            return False
        for k in range(s.duration):
            per = p.period + k
            for table, key in (
                (self.teacher, (s.teacher_id, p.day, per)),
                (self.section, (s.section_id, p.day, per)),
                (self.room, (p.room_id, p.day, per)),
            ):
                o = table.get(key)
                if o is not None and o != s.id and o not in ignore:
                    return False
        return True

    def place(self, s: Session, p: Placement) -> None:
        self.course_day[(s.course_id, p.day)] = s.id
        for k in range(s.duration):
            per = p.period + k
            self.teacher[(s.teacher_id, p.day, per)] = s.id
            self.section[(s.section_id, p.day, per)] = s.id
            self.room[(p.room_id, p.day, per)] = s.id

    def remove(self, s: Session, p: Placement) -> None:
        if self.course_day.get((s.course_id, p.day)) == s.id:
            del self.course_day[(s.course_id, p.day)]
        for k in range(s.duration):
            per = p.period + k
            for table, key in (
                (self.teacher, (s.teacher_id, p.day, per)),
                (self.section, (s.section_id, p.day, per)),
                (self.room, (p.room_id, p.day, per)),
            ):
                if table.get(key) == s.id:
                    del table[key]


# --------------------------------------------------------------------------- #
# Hard constraints - one checker per constraint
# --------------------------------------------------------------------------- #
def _usage(problem: Problem, tt: Timetable, key_fn):
    """Map (resource, day, period) -> [session ids] for every occupied slot."""
    usage: dict[tuple, list[str]] = defaultdict(list)
    for sid, p in tt.items():
        s = problem.session_by_id[sid]
        for slot in p.occupied(s.duration):
            usage[(key_fn(s, p), slot.day, slot.period)].append(sid)
    return usage


def _clash(problem: Problem, tt: Timetable, name: str, what: str, key_fn) -> list[Violation]:
    g = problem.grid
    out = []
    for (res, d, per), sids in _usage(problem, tt, key_fn).items():
        if len(sids) > 1:
            slot_txt = g.short(Slot(d, per))
            out.append(Violation(name, f"{what} {res} has {len(sids)} sessions at {slot_txt}", sorted(sids)))
    return out


def check_teacher_clash(problem: Problem, tt: Timetable) -> list[Violation]:
    """H1: a teacher cannot teach two sessions in the same slot."""
    return _clash(problem, tt, "teacher_clash", "Teacher", lambda s, p: s.teacher_id)


def check_room_clash(problem: Problem, tt: Timetable) -> list[Violation]:
    """H2: a room cannot host two sessions in the same slot."""
    return _clash(problem, tt, "room_clash", "Room", lambda s, p: p.room_id)


def check_section_clash(problem: Problem, tt: Timetable) -> list[Violation]:
    """H3: a section cannot attend two sessions in the same slot."""
    return _clash(problem, tt, "section_clash", "Section", lambda s, p: s.section_id)


def check_capacity(problem: Problem, tt: Timetable) -> list[Violation]:
    """H4: room capacity >= section student count."""
    out = []
    for sid, p in tt.items():
        s = problem.session_by_id[sid]
        room, sec = problem.rooms[p.room_id], problem.sections[s.section_id]
        if room.capacity < sec.student_count:
            out.append(Violation(
                "capacity",
                f"{room.name} (capacity {room.capacity}) is too small for {sec.name} ({sec.student_count} students)",
                [sid],
            ))
    return out


def check_room_type(problem: Problem, tt: Timetable) -> list[Violation]:
    """H5: room type must match the course type (lab sessions need a lab)."""
    out = []
    for sid, p in tt.items():
        s = problem.session_by_id[sid]
        room = problem.rooms[p.room_id]
        if room.type != s.type:
            out.append(Violation("room_type", f"{s.type} session placed in {room.type} room {room.name}", [sid]))
    return out


def check_teacher_unavailable(problem: Problem, tt: Timetable) -> list[Violation]:
    """H6: a teacher is never scheduled in one of their unavailable slots."""
    g = problem.grid
    out = []
    for sid, p in tt.items():
        s = problem.session_by_id[sid]
        blocked = set(problem.teachers[s.teacher_id].unavailable_slots)
        for slot in p.occupied(s.duration):
            if slot in blocked:
                out.append(Violation(
                    "teacher_unavailable",
                    f"{problem.teachers[s.teacher_id].name} is unavailable at {g.short(slot)}",
                    [sid],
                ))
    return out


def check_lab_consecutive(problem: Problem, tt: Timetable) -> list[Violation]:
    """
    H7: a multi-slot session (lab) takes `duration` consecutive slots on the
    same day in the same room. The Placement encoding already fixes day and
    room for all its slots, so what can break is running past the last period.
    """
    out = []
    n_periods = problem.grid.n_periods
    for sid, p in tt.items():
        s = problem.session_by_id[sid]
        if p.period + s.duration > n_periods:
            out.append(Violation(
                "lab_consecutive",
                f"{problem.session_label(sid)} needs {s.duration} consecutive periods but starts at period {p.period + 1}",
                [sid],
            ))
    return out


def check_same_course_day(problem: Problem, tt: Timetable) -> list[Violation]:
    """H8: two sessions of the same course must not fall on the same day."""
    by_day: dict[tuple, list[str]] = defaultdict(list)
    for sid, p in tt.items():
        by_day[(problem.session_by_id[sid].course_id, p.day)].append(sid)
    return [
        Violation("same_course_day", f"{problem.courses[c].title} has {len(v)} sessions on {problem.grid.days[d]}", sorted(v))
        for (c, d), v in by_day.items()
        if len(v) > 1
    ]


def check_completeness(problem: Problem, tt: Timetable) -> list[Violation]:
    """Every session placed exactly once, inside the grid, in an existing room."""
    out = []
    for s in problem.sessions:
        if s.id not in tt:
            out.append(Violation("unscheduled", f"{problem.session_label(s.id)} is not scheduled", [s.id]))
    for sid, p in tt.items():
        if sid not in problem.session_by_id:
            out.append(Violation("unknown_session", f"Unknown session {sid}", [sid]))
        elif p.room_id not in problem.rooms:
            out.append(Violation("unknown_room", f"Unknown room {p.room_id}", [sid]))
        elif not (0 <= p.day < problem.grid.n_days and 0 <= p.period < problem.grid.n_periods):
            out.append(Violation("outside_grid", f"{sid} is outside the time grid", [sid]))
    return out


HARD_CONSTRAINTS = [
    ("teacher_clash", "A teacher cannot teach two sessions in the same slot", check_teacher_clash),
    ("room_clash", "A room cannot host two sessions in the same slot", check_room_clash),
    ("section_clash", "A section cannot have two sessions in the same slot", check_section_clash),
    ("capacity", "Room capacity >= section student count", check_capacity),
    ("room_type", "Room type must match course type (lab -> lab room)", check_room_type),
    ("teacher_unavailable", "A teacher is never scheduled in their unavailable slots", check_teacher_unavailable),
    ("lab_consecutive", "Lab sessions take 2 consecutive slots on the same day in the same room", check_lab_consecutive),
    ("same_course_day", "Two sessions of the same course should not fall on the same day", check_same_course_day),
]


def check_hard(problem: Problem, tt: Timetable, require_complete: bool = True) -> list[Violation]:
    """All hard-constraint violations of a timetable (empty list = feasible)."""
    out: list[Violation] = []
    if require_complete:
        out += check_completeness(problem, tt)
        if out:  # unknown ids/rooms would break the other checkers
            tt = {k: v for k, v in tt.items() if k in problem.session_by_id and v.room_id in problem.rooms}
    for _key, _desc, fn in HARD_CONSTRAINTS:
        out += fn(problem, tt)
    return out


# --------------------------------------------------------------------------- #
# Soft constraints - weighted penalty
# --------------------------------------------------------------------------- #
@dataclass
class SoftReport:
    total: float
    breakdown: dict[str, float]  # weighted penalty per soft constraint
    counts: dict[str, float]  # raw (unweighted) amount per soft constraint


def soft_penalty(problem: Problem, tt: Timetable, weights: dict | None = None) -> SoftReport:
    """
    Weighted sum of soft-constraint penalties (lower is better).

    preferred_slots  : sessions (of teachers that HAVE preferences) outside the preferred slots
    section_gaps     : free periods between a section's first and last class of a day
    teacher_overload : teaching periods above Teacher.max_hours_per_day, per day
    section_overload : sessions above MAX_SESSIONS_PER_DAY in a section's day
    late_classes     : sessions that occupy the last period of the day
    uneven_spread    : population std-dev of a section's periods per day
    room_underuse    : sessions in a room with capacity > UNDERUSE_RATIO x students
    """
    w = weights if weights is not None else problem.weights
    g = problem.grid
    last = g.n_periods - 1
    counts = dict.fromkeys(SOFT_LABELS, 0.0)

    section_periods: dict[tuple, list[int]] = defaultdict(list)  # (section, day) -> periods
    section_sessions: dict[tuple, int] = defaultdict(int)
    teacher_periods: dict[tuple, int] = defaultdict(int)
    pref_cache: dict[str, frozenset] = {}

    for sid, p in tt.items():
        s = problem.session_by_id[sid]
        teacher = problem.teachers[s.teacher_id]
        if teacher.preferred_slots:
            pref = pref_cache.get(teacher.id)
            if pref is None:
                pref = pref_cache[teacher.id] = frozenset(teacher.preferred_slots)
            if any(slot not in pref for slot in p.occupied(s.duration)):
                counts["preferred_slots"] += 1
        if p.period + s.duration - 1 >= last:
            counts["late_classes"] += 1
        room = problem.rooms[p.room_id]
        if room.capacity > UNDERUSE_RATIO * problem.sections[s.section_id].student_count:
            counts["room_underuse"] += 1
        key = (s.section_id, p.day)
        section_sessions[key] += 1
        section_periods[key].extend(range(p.period, p.period + s.duration))
        teacher_periods[(s.teacher_id, p.day)] += s.duration

    for periods in section_periods.values():
        counts["section_gaps"] += (max(periods) - min(periods) + 1) - len(set(periods))
    for n in section_sessions.values():
        counts["section_overload"] += max(0, n - MAX_SESSIONS_PER_DAY)
    for (tid, _d), n in teacher_periods.items():
        counts["teacher_overload"] += max(0, n - problem.teachers[tid].max_hours_per_day)

    load: dict[str, list[int]] = {sec: [0] * g.n_days for sec in problem.sections}
    for (sec, d), periods in section_periods.items():
        load[sec][d] = len(periods)
    for sec, daily in load.items():
        if any(daily):
            counts["uneven_spread"] += statistics.pstdev(daily)

    breakdown = {k: round(counts[k] * float(w.get(k, 0)), 4) for k in counts}
    return SoftReport(round(sum(breakdown.values()), 4), breakdown, counts)


def session_soft_contributions(
    problem: Problem, tt: Timetable, session_id: str, weights: dict | None = None
) -> list[tuple[str, float, str]]:
    """Soft-penalty terms that involve one session: [(key, weighted amount, reason)]."""
    w = weights if weights is not None else problem.weights
    g = problem.grid
    s = problem.session_by_id[session_id]
    p = tt[session_id]
    teacher = problem.teachers[s.teacher_id]
    section = problem.sections[s.section_id]
    room = problem.rooms[p.room_id]
    out: list[tuple[str, float, str]] = []

    if teacher.preferred_slots and any(sl not in set(teacher.preferred_slots) for sl in p.occupied(s.duration)):
        out.append(("preferred_slots", w["preferred_slots"], f"{teacher.name} prefers other slots"))
    if p.period + s.duration - 1 >= g.n_periods - 1:
        out.append(("late_classes", w["late_classes"], "occupies the last period of the day"))
    if room.capacity > UNDERUSE_RATIO * section.student_count:
        out.append(("room_underuse", w["room_underuse"],
                    f"{room.name} seats {room.capacity} but {section.name} has {section.student_count} students"))

    # Day-level terms (shared with the other sessions of the same day)
    same_day = [(o, q) for o, q in tt.items()
                if q.day == p.day and problem.session_by_id[o].section_id == s.section_id]
    periods = sorted({q.period + k for o, q in same_day for k in range(problem.session_by_id[o].duration)})
    gaps = (periods[-1] - periods[0] + 1) - len(periods) if periods else 0
    if gaps:
        out.append(("section_gaps", gaps * w["section_gaps"],
                    f"{section.name} has {gaps} free period(s) between classes on {g.days[p.day]} (shared by the day)"))
    if len(same_day) > MAX_SESSIONS_PER_DAY:
        extra = len(same_day) - MAX_SESSIONS_PER_DAY
        out.append(("section_overload", extra * w["section_overload"],
                    f"{section.name} has {len(same_day)} sessions on {g.days[p.day]} (shared by the day)"))
    t_periods = sum(problem.session_by_id[o].duration for o, q in tt.items()
                    if q.day == p.day and problem.session_by_id[o].teacher_id == s.teacher_id)
    if t_periods > teacher.max_hours_per_day:
        extra = t_periods - teacher.max_hours_per_day
        out.append(("teacher_overload", extra * w["teacher_overload"],
                    f"{teacher.name} teaches {t_periods} periods on {g.days[p.day]} (max {teacher.max_hours_per_day})"))
    return out

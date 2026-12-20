"""
CSP formulation: variables, domains and the constraint graph.

Variables : one per course session (Problem.sessions).
Values    : (start slot, room) pairs, encoded as a single int for speed:
                value = time_index * n_rooms + room_index
            where time_index = day * n_periods + period.
Domains   : every value that satisfies the UNARY hard constraints
              H4 capacity, H5 room type, H6 teacher unavailable, H7 lab fits in the day.
Graph     : two variables are neighbours when a BINARY hard constraint links them:
              PERSON - same teacher or same section  (H1/H3: no time overlap, any room)
              ROOM   - their domains share a room     (H2: no time overlap in that room)
              COURSE - sessions of the same course    (H8: not on the same day)
"""
from __future__ import annotations

from collections import defaultdict

from ..models import Placement, Problem, Session

PERSON = 1
ROOM = 2
COURSE = 4


class CSPModel:
    """Pre-computed CSP structure shared by the solver, AC-3 and the optimizers."""

    def __init__(self, problem: Problem):
        self.problem = problem
        g = problem.grid
        self.n_days, self.n_periods = g.n_days, g.n_periods
        self.n_times = g.n_slots
        self.room_ids: list[str] = sorted(problem.rooms)
        self.room_index = {r: i for i, r in enumerate(self.room_ids)}
        self.n_rooms = len(self.room_ids)

        self.sessions: list[Session] = list(problem.sessions)
        self.session: dict[str, Session] = {s.id: s for s in self.sessions}
        self.var_ids: list[str] = [s.id for s in self.sessions]

        self.initial_domains: dict[str, frozenset[int]] = {}
        # Why values were removed by unary constraints (used by diagnostics / explanations)
        self.domain_notes: dict[str, dict] = {}
        self._build_domains()

        self.links: dict[str, dict[str, int]] = defaultdict(dict)  # var -> {neighbour: flags}
        self._build_links()

        self._build_occupancy_tables()
        self._conflict_cache: dict[tuple, frozenset[int]] = {}
        self._bound_cache: dict[tuple, int] = {}

    # ------------------------------------------------------------------ #
    # Value encoding
    # ------------------------------------------------------------------ #
    def encode(self, time_index: int, room_idx: int) -> int:
        return time_index * self.n_rooms + room_idx

    def decode(self, value: int) -> tuple[int, int]:
        """value -> (start time index, room index)"""
        return divmod(value, self.n_rooms)

    def to_placement(self, value: int) -> Placement:
        t, r = divmod(value, self.n_rooms)
        return Placement(t // self.n_periods, t % self.n_periods, self.room_ids[r])

    def from_placement(self, p: Placement) -> int:
        return self.encode(p.day * self.n_periods + p.period, self.room_index[p.room_id])

    # ------------------------------------------------------------------ #
    # Domains (unary constraints)
    # ------------------------------------------------------------------ #
    def _build_domains(self) -> None:
        pb = self.problem
        for s in self.sessions:
            section = pb.sections[s.section_id]
            teacher = pb.teachers[s.teacher_id]
            blocked = {(sl.day, sl.period) for sl in teacher.unavailable_slots}
            type_ok = [r for r in self.room_ids if pb.rooms[r].type == s.type]
            rooms_ok = [r for r in type_ok if pb.rooms[r].capacity >= section.student_count]
            starts_fit = [
                (d, p) for d in range(self.n_days) for p in range(self.n_periods) if p + s.duration <= self.n_periods
            ]
            starts_ok = [
                (d, p) for d, p in starts_fit if all((d, p + k) not in blocked for k in range(s.duration))
            ]
            self.initial_domains[s.id] = frozenset(
                self.encode(d * self.n_periods + p, self.room_index[r]) for d, p in starts_ok for r in rooms_ok
            )
            self.domain_notes[s.id] = {
                "all_values": self.n_times * self.n_rooms,
                "rooms_of_type": len(type_ok),
                "rooms_ok": rooms_ok,
                "starts_that_fit": len(starts_fit),
                "starts_available": len(starts_ok),
                "students": section.student_count,
            }

    # ------------------------------------------------------------------ #
    # Constraint graph (binary constraints)
    # ------------------------------------------------------------------ #
    def _build_links(self) -> None:
        rooms_of = {v: {val % self.n_rooms for val in self.initial_domains[v]} for v in self.var_ids}
        ss = self.sessions
        for i, a in enumerate(ss):
            for b in ss[i + 1:]:
                flags = 0
                if a.teacher_id == b.teacher_id or a.section_id == b.section_id:
                    flags |= PERSON
                if a.course_id == b.course_id:
                    flags |= COURSE
                if rooms_of[a.id] & rooms_of[b.id]:
                    flags |= ROOM
                if flags:
                    self.links[a.id][b.id] = flags
                    self.links[b.id][a.id] = flags

    def neighbors(self, var: str) -> dict[str, int]:
        return self.links.get(var, {})

    def degree(self, var: str, unassigned: set[str] | None = None) -> int:
        """
        Number of (unassigned) neighbours linked by a teacher, section or course
        constraint. The room constraint links nearly every pair of same-type
        sessions, so it would not distinguish variables and is left out.
        """
        return sum(
            1 for o, f in self.neighbors(var).items()
            if f & (PERSON | COURSE) and (unassigned is None or o in unassigned)
        )

    # ------------------------------------------------------------------ #
    # Conflict sets: which values of Y are ruled out by X = v ?
    # ------------------------------------------------------------------ #
    def _build_occupancy_tables(self) -> None:
        """For every duration d: which values (start, room) occupy time t / (t, room) / day."""
        self.occ_any: dict[int, list[set[int]]] = {}
        self.occ_room: dict[int, list[list[set[int]]]] = {}
        self.by_day: dict[int, list[set[int]]] = {}
        for d in {s.duration for s in self.sessions} | {1}:
            occ_any = [set() for _ in range(self.n_times)]
            occ_room = [[set() for _ in range(self.n_rooms)] for _ in range(self.n_times)]
            by_day = [set() for _ in range(self.n_days)]
            for t in range(self.n_times):
                if t % self.n_periods + d > self.n_periods:
                    continue  # would run past the end of the day
                for r in range(self.n_rooms):
                    v = self.encode(t, r)
                    by_day[t // self.n_periods].add(v)
                    for k in range(d):
                        occ_any[t + k].add(v)
                        occ_room[t + k][r].add(v)
            self.occ_any[d], self.occ_room[d], self.by_day[d] = occ_any, occ_room, by_day

    def conflict_values(self, v: int, dur_x: int, dur_y: int, flags: int) -> frozenset[int]:
        """All values of a neighbour Y (duration dur_y) inconsistent with X = v."""
        key = (v, dur_x, dur_y, flags)
        hit = self._conflict_cache.get(key)
        if hit is not None:
            return hit
        t, r = divmod(v, self.n_rooms)
        out: set[int] = set()
        if flags & PERSON:  # same teacher/section: no overlap in ANY room
            for k in range(dur_x):
                out |= self.occ_any[dur_y][t + k]
        elif flags & ROOM:  # only the room is shared: no overlap in THIS room
            for k in range(dur_x):
                out |= self.occ_room[dur_y][t + k][r]
        if flags & COURSE:  # same course: not on the same day
            out |= self.by_day[dur_y][t // self.n_periods]
        res = frozenset(out)
        self._conflict_cache[key] = res
        return res

    def conflicts(self, x: str, v: int, y: str) -> frozenset[int]:
        flags = self.links[x].get(y, 0)
        if not flags:
            return frozenset()
        return self.conflict_values(v, self.session[x].duration, self.session[y].duration, flags)

    def consistent(self, x: str, vx: int, y: str, vy: int) -> bool:
        """Binary consistency check between X = vx and Y = vy."""
        return vy not in self.conflicts(x, vx, y)

    def max_conflicts(self, x: str, y: str) -> int:
        """
        Upper bound on |conflict set| for ANY single value of X against Y.
        Used by AC-3: if |D(Y)| exceeds it, every value of X must still have a
        support in D(Y), so revise(X, Y) can be skipped without checking.
        """
        dx, dy, f = self.session[x].duration, self.session[y].duration, self.links[x].get(y, 0)
        key = (dx, dy, f)
        if key not in self._bound_cache:
            self._bound_cache[key] = max(
                (len(self.conflict_values(v, dx, dy, f)) for v in self._all_values(dx)), default=0
            )
        return self._bound_cache[key]

    def _all_values(self, duration: int):
        for t in range(self.n_times):
            if t % self.n_periods + duration <= self.n_periods:
                for r in range(self.n_rooms):
                    yield self.encode(t, r)

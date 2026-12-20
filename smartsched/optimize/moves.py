"""
Neighbourhood moves that never break a hard constraint.

* relocate - move one session to another (slot, room) from its domain that is
             free for its teacher, section and room (and keeps course days distinct)
* swap     - exchange the placements of two sessions of the same type/duration
             if both stay valid

Both moves change the timetable IN PLACE and return an "undo record", so
Simulated Annealing can reject a move cheaply, and both are used as the GA's
mutation operator.
"""
from __future__ import annotations

import random

from ..constraints import Occupancy
from ..csp.variables import CSPModel
from ..models import Placement, Problem, Timetable

Undo = list[tuple[str, Placement]]


class Neighborhood:
    def __init__(self, problem: Problem, model: CSPModel | None = None):
        self.problem = problem
        model = model or CSPModel(problem)
        # Unary-valid placements per session (capacity, type, availability, lab fits)
        self.domain: dict[str, list[Placement]] = {
            sid: [model.to_placement(v) for v in sorted(vals)] for sid, vals in model.initial_domains.items()
        }
        self.domain_set = {sid: set(ps) for sid, ps in self.domain.items()}
        self.sids = list(self.domain)
        groups: dict[tuple, list[str]] = {}
        for s in problem.sessions:
            groups.setdefault((s.type, s.duration), []).append(s.id)
        self.swap_group = {s.id: groups[(s.type, s.duration)] for s in problem.sessions}

    # ------------------------------------------------------------------ #
    def valid_placements(self, tt: Timetable, occ: Occupancy, sid: str) -> list[Placement]:
        s = self.problem.session_by_id[sid]
        cur = tt.get(sid)
        return [p for p in self.domain[sid] if p != cur and occ.can_place(s, p, ignore=(sid,))]

    def _set(self, tt: Timetable, occ: Occupancy, sid: str, p: Placement) -> None:
        s = self.problem.session_by_id[sid]
        occ.remove(s, tt[sid])
        tt[sid] = p
        occ.place(s, p)

    def relocate(self, tt: Timetable, occ: Occupancy, rng: random.Random, sid: str | None = None,
                 tries: int = 25) -> Undo | None:
        """Move one session to a random valid placement."""
        sid = sid or rng.choice(self.sids)
        s = self.problem.session_by_id[sid]
        dom = self.domain[sid]
        candidates = rng.sample(dom, min(tries, len(dom)))
        for p in candidates:
            if p != tt[sid] and occ.can_place(s, p, ignore=(sid,)):
                old = tt[sid]
                self._set(tt, occ, sid, p)
                return [(sid, old)]
        return None

    def swap(self, tt: Timetable, occ: Occupancy, rng: random.Random, tries: int = 10) -> Undo | None:
        """Exchange the placements of two compatible sessions."""
        pb = self.problem
        for _ in range(tries):
            a = rng.choice(self.sids)
            b = rng.choice(self.swap_group[a])
            pa, pb_ = tt[a], tt[b]
            if a == b or pa == pb_ or pb_ not in self.domain_set[a] or pa not in self.domain_set[b]:
                continue
            sa, sb = pb.session_by_id[a], pb.session_by_id[b]
            occ.remove(sa, pa)
            occ.remove(sb, pb_)
            if occ.can_place(sa, pb_):
                occ.place(sa, pb_)
                if occ.can_place(sb, pa):
                    occ.place(sb, pa)
                    tt[a], tt[b] = pb_, pa
                    return [(a, pa), (b, pb_)]
                occ.remove(sa, pb_)
            occ.place(sa, pa)
            occ.place(sb, pb_)
        return None

    def random_move(self, tt: Timetable, occ: Occupancy, rng: random.Random, swap_prob: float = 0.3) -> Undo | None:
        if rng.random() < swap_prob:
            undo = self.swap(tt, occ, rng)
            if undo:
                return undo
        return self.relocate(tt, occ, rng)

    def undo(self, tt: Timetable, occ: Occupancy, undo: Undo) -> None:
        pb = self.problem
        for sid, _old in undo:
            occ.remove(pb.session_by_id[sid], tt[sid])
        for sid, old in undo:
            tt[sid] = old
            occ.place(pb.session_by_id[sid], old)

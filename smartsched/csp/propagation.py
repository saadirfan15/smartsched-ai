"""
Constraint propagation (inference): forward checking and AC-3.

Both functions shrink domains IN PLACE and append every removal to a
`removals` log [(var, removed_values), ...] so the backtracking solver can
undo them exactly when it backtracks (see `restore`).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .variables import CSPModel

Domains = dict[str, set[int]]
Removals = list[tuple[str, set[int]]]


@dataclass
class PropagationStats:
    fc_pruned: int = 0  # values removed by forward checking
    ac3_revisions: int = 0  # revise() calls
    ac3_pruned: int = 0  # values removed by AC-3


def restore(domains: Domains, removals: Removals) -> None:
    """Undo removals (newest first)."""
    for var, vals in reversed(removals):
        domains[var] |= vals


# --------------------------------------------------------------------------- #
# Forward checking
# --------------------------------------------------------------------------- #
def forward_check(
    model: CSPModel,
    domains: Domains,
    var: str,
    value: int,
    unassigned: set[str],
    removals: Removals,
    stats: PropagationStats,
) -> str | None:
    """
    After assigning var = value, delete from every UNASSIGNED neighbour's
    domain the values that conflict with it.

    Returns None on success, or the id of a neighbour whose domain became
    empty (a dead end detected early, before descending further).
    """
    dur_x = model.session[var].duration
    for y, flags in model.neighbors(var).items():
        if y not in unassigned:
            continue
        removed = domains[y] & model.conflict_values(value, dur_x, model.session[y].duration, flags)
        if removed:
            domains[y] -= removed
            removals.append((y, removed))
            stats.fc_pruned += len(removed)
            if not domains[y]:
                return y
    return None


# --------------------------------------------------------------------------- #
# AC-3
# --------------------------------------------------------------------------- #
def revise(model: CSPModel, domains: Domains, xi: str, xj: str) -> set[int]:
    """
    Make arc (Xi -> Xj) consistent: remove every value of Xi that has NO
    supporting value in D(Xj). Returns the set of removed values.

    A value vi is unsupported exactly when every value of D(Xj) conflicts with
    it, i.e. D(Xj) is a subset of conflicts(vi). Shortcut: if |D(Xj)| is larger
    than the biggest conflict set any vi can have, nothing can be removed.
    """
    dj = domains[xj]
    if len(dj) > model.max_conflicts(xi, xj):
        return set()
    dur_i, dur_j = model.session[xi].duration, model.session[xj].duration
    flags = model.links[xi][xj]
    return {vi for vi in domains[xi] if dj <= model.conflict_values(vi, dur_i, dur_j, flags)}


def ac3(
    model: CSPModel,
    domains: Domains,
    stats: PropagationStats,
    queue: list[tuple[str, str]] | None = None,
    removals: Removals | None = None,
) -> tuple[bool, str | None]:
    """
    AC-3 (Mackworth, 1977).

    queue = None -> start with every arc of the constraint graph (preprocessing)
    queue = arcs -> start from the given arcs (MAC: arcs pointing to the
                    variable that was just assigned)

    Whenever D(Xi) shrinks, all arcs (Xk -> Xi) are re-queued, because values
    of Xk may have lost their only support in Xi.

    Returns (True, None) if every domain stays non-empty, otherwise
    (False, var) where `var` is the variable whose domain was wiped out.
    """
    if queue is None:
        queue = [(xi, xj) for xi in model.var_ids for xj in model.neighbors(xi)]
    q = deque(queue)
    in_queue = set(q)
    while q:
        xi, xj = q.popleft()
        in_queue.discard((xi, xj))
        stats.ac3_revisions += 1
        removed = revise(model, domains, xi, xj)
        if not removed:
            continue
        domains[xi] -= removed
        stats.ac3_pruned += len(removed)
        if removals is not None:
            removals.append((xi, removed))
        if not domains[xi]:
            return False, xi
        for xk in model.neighbors(xi):
            if xk != xj and (xk, xi) not in in_queue:
                q.append((xk, xi))
                in_queue.add((xk, xi))
    return True, None

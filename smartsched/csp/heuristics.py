"""
Search-ordering heuristics for backtracking.

Variable ordering ("which session do we place next?")
    MRV    - Minimum Remaining Values: pick the variable with the fewest legal
             values left ("fail-first": the most constrained session).
    Degree - tie-breaker: prefer the variable involved in the most constraints
             with other UNASSIGNED variables (it constrains the future most).
    (off)  - static order = order of the sessions in the input.

Value ordering ("which (slot, room) do we try first?")
    LCV    - Least Constraining Value: try first the value that rules out the
             fewest values in the neighbours' domains ("fail-last": keep the
             most options open for the rest of the search).
    (off)  - natural order (Mon-1 first, then Mon-2, ...), or shuffled when a
             random generator is given (used to diversify the GA population).
"""
from __future__ import annotations

import random
from typing import Callable

from .variables import CSPModel


def select_unassigned_variable(
    model: CSPModel,
    unassigned: set[str],
    remaining: Callable[[str], int],
    use_mrv: bool,
    use_degree: bool,
    rng: random.Random | None = None,
) -> tuple[str, int]:
    """
    Choose the next variable. `remaining(var)` returns its number of legal
    values (the current domain size when forward checking is on).
    Returns (variable, its remaining-value count).
    """
    order = {v: i for i, v in enumerate(model.var_ids)}
    if not use_mrv and not use_degree:
        var = min(unassigned, key=order.__getitem__)
        return var, remaining(var)

    best_var, best_key, best_rem = None, None, 0
    for var in unassigned:
        rem = remaining(var) if use_mrv else 0
        deg = model.degree(var, unassigned) if use_degree else 0
        tie = rng.random() if rng else order[var]
        key = (rem, -deg, tie)  # fewest values first, then highest degree
        if best_key is None or key < best_key:
            best_var, best_key, best_rem = var, key, rem
    if not use_mrv:
        best_rem = remaining(best_var)
    return best_var, best_rem


def lcv_scores(
    model: CSPModel,
    domains: dict[str, set[int]],
    var: str,
    values: list[int],
    unassigned: set[str],
) -> dict[int, int]:
    """For every candidate value: how many neighbour values it would eliminate."""
    dur_x = model.session[var].duration
    neigh = [
        (domains[y], model.session[y].duration, f)
        for y, f in model.neighbors(var).items()
        if y in unassigned
    ]
    cv = model.conflict_values
    return {v: sum(len(dy & cv(v, dur_x, dur_y, f)) for dy, dur_y, f in neigh) for v in values}


def order_domain_values(
    model: CSPModel,
    domains: dict[str, set[int]],
    var: str,
    unassigned: set[str],
    use_lcv: bool,
    rng: random.Random | None = None,
) -> tuple[list[int], dict[int, int] | None]:
    """Return (values in the order to try them, LCV scores or None)."""
    values = sorted(domains[var])
    if rng:
        rng.shuffle(values)  # random tie order (sorting below is stable)
    if not use_lcv:
        return values, None
    scores = lcv_scores(model, domains, var, values, unassigned)
    values.sort(key=scores.__getitem__)
    return values, scores

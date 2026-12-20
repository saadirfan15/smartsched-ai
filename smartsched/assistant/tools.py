"""
Tools of the SmartSched assistant agent.

Each tool is a plain Python function over the timetable data. The same functions serve two
"brains" (see llm.py and local.py):
  * Claude (online): picks tools itself through the Messages API tool-use loop.
  * Local mode (offline): a keyword-based intent parser calls the same tools.

Read-only tools are available to everyone. The two editing tools (suggest_moves, move_class)
are offered only on the admin side, and move_class re-checks every hard constraint before it
changes anything, so the assistant can never introduce a clash.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable

from ..agenda import now_and_next, week_items, weekday_of
from ..constraints import Occupancy, check_hard, soft_penalty
from ..explain import explain_session
from ..export import _matches
from ..models import SOFT_LABELS, Placement, Problem, Slot, Timetable


class ToolError(Exception):
    """A problem with the tool input that the caller (Claude or the user) can fix."""


@dataclass
class ToolContext:
    problem: Problem
    tt: Timetable | None
    label: str = ""
    csp_result: object | None = None
    can_edit: bool = False
    now: Callable[[], datetime] = datetime.now
    changed: bool = False                     # set by move_class
    _neighborhood: object | None = field(default=None, repr=False)


# --------------------------------------------------------------------------- #
# Name resolution: "6C", "bscs-6c", "Sheikh", "room 103", "cs351" ...
# --------------------------------------------------------------------------- #
def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _source(problem: Problem, kind: str) -> dict:
    try:
        return {"section": problem.sections, "teacher": problem.teachers, "room": problem.rooms}[kind]
    except KeyError:
        raise ToolError("kind must be 'section', 'teacher' or 'room'") from None


def resolve(problem: Problem, kind: str, name: str) -> tuple[str, str]:
    """(id, display name) of the section / teacher / room best matching `name`."""
    src = _source(problem, kind)
    q = _norm(name)
    if not q:
        raise ToolError(f"Please give a {kind} name.")
    exact = [k for k, v in src.items() if q in (_norm(k), _norm(v.name))]
    if exact:
        return exact[0], src[exact[0]].name
    hits = [k for k, v in src.items() if q in _norm(v.name) or q in _norm(k)]
    if kind == "teacher":  # surname or any word of the name
        hits += [k for k, v in src.items() if k not in hits and any(_norm(w) == q for w in v.name.split())]
    if len(hits) == 1:
        return hits[0], src[hits[0]].name
    options = ", ".join(src[k].name for k in (hits or list(src))[:12])
    if hits:
        raise ToolError(f"'{name}' matches several {kind}s: {options}. Which one?")
    raise ToolError(f"No {kind} called '{name}'. Known {kind}s include: {options}.")


def resolve_day(problem: Problem, day: str, now: datetime) -> int:
    """Grid day index from 'Mon', 'monday', 'today', 'kal'/'tomorrow', 'aaj'."""
    d = day.strip().lower()
    if d in ("today", "aaj"):
        target = now.weekday()
    elif d in ("tomorrow", "kal"):
        target = (now + timedelta(days=1)).weekday()
    else:
        target = weekday_of(d)
    for i, name in enumerate(problem.grid.days):
        if weekday_of(name) == target and target is not None:
            return i
    if d in ("today", "aaj", "tomorrow", "kal"):
        raise ToolError(f"There are no classes on {['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'][target]}.")
    raise ToolError(f"Unknown day '{day}'. Days: {', '.join(problem.grid.days)}.")


def _need_tt(ctx: ToolContext) -> Timetable:
    if not ctx.tt:
        raise ToolError("No timetable is available yet. An admin has to generate (and publish) one first.")
    return ctx.tt


def _line(ctx: ToolContext, sid: str, show: str) -> str:
    """One readable line for a class: time, course, and the details `show` asks for."""
    pb, tt = ctx.problem, ctx.tt
    s = pb.session_by_id[sid]
    c = pb.courses[s.course_id]
    pl = tt[sid]
    g = pb.grid
    end_p = min(pl.period + s.duration - 1, g.n_periods - 1)
    start = g.period_labels[pl.period].split("-")[0]
    end = g.period_labels[end_p].split("-")[-1]
    parts = [f"{g.days[pl.day]} P{pl.period + 1}{'-' + str(end_p + 1) if s.duration > 1 else ''} ({start}-{end})",
             f"{c.code} {c.title} ({'lab' if s.type == 'lab' else 'lecture'} {s.index}/{s.of})"]
    if "room" in show:
        parts.append(pb.rooms[pl.room_id].name)
    if "teacher" in show:
        parts.append(pb.teachers[s.teacher_id].name)
    if "section" in show:
        parts.append(pb.sections[s.section_id].name)
    return " | ".join(parts)


def _find_sessions(ctx: ToolContext, course_code: str, section: str = "", lecture: int = 0) -> list[str]:
    pb = ctx.problem
    q = _norm(course_code)
    sec_id = resolve(pb, "section", section)[0] if section else None
    sids = [s.id for s in pb.sessions
            if _norm(pb.courses[s.course_id].code) == q and (sec_id is None or s.section_id == sec_id)]
    if not sids:
        codes = sorted({c.code for c in pb.courses.values()})
        raise ToolError(f"No course '{course_code}'{' in ' + section if section else ''}. Codes: {', '.join(codes[:25])}.")
    if lecture:
        sids = [sid for sid in sids if pb.session_by_id[sid].index == lecture] or sids
    return sids


# --------------------------------------------------------------------------- #
# Read-only tools
# --------------------------------------------------------------------------- #
def list_entities(ctx: ToolContext, kind: str) -> str:
    if kind == "course":
        rows = sorted({(c.code, c.title) for c in ctx.problem.courses.values()})
        return "Courses: " + "; ".join(f"{a} {b}" for a, b in rows)
    src = _source(ctx.problem, kind)
    return f"{kind.title()}s ({len(src)}): " + ", ".join(v.name for v in src.values())


def get_schedule(ctx: ToolContext, kind: str, name: str, day: str = "") -> str:
    tt = _need_tt(ctx)
    eid, display = resolve(ctx.problem, kind, name)
    sids = sorted((sid for sid in tt if _matches(ctx.problem, tt, sid, kind, eid)),
                  key=lambda s: (tt[s].day, tt[s].period))
    if day:
        d = resolve_day(ctx.problem, day, ctx.now())
        sids = [s for s in sids if tt[s].day == d]
    show = {"section": "room teacher", "teacher": "room section", "room": "section teacher"}[kind]
    when = f" on {ctx.problem.grid.days[resolve_day(ctx.problem, day, ctx.now())]}" if day else " this week"
    if not sids:
        return f"{display} has no classes{when}."
    return f"Classes for {display}{when} ({len(sids)}):\n" + "\n".join(_line(ctx, s, show) for s in sids)


def next_class(ctx: ToolContext, kind: str, name: str) -> str:
    tt = _need_tt(ctx)
    eid, display = resolve(ctx.problem, kind, name)
    now = ctx.now()
    current, upcoming = now_and_next(week_items(ctx.problem, tt, kind, eid), now)
    show = {"section": "room teacher", "teacher": "room section", "room": "section teacher"}[kind]
    out = [f"Now: {now:%A %H:%M}."]
    out.append(f"Happening now for {display}: {_line(ctx, current.session_id, show)}" if current
               else f"{display} has no class right now.")
    out.append(f"Next class: {_line(ctx, upcoming.session_id, show)}" if upcoming else "No upcoming class found.")
    return "\n".join(out)


def find_free_rooms(ctx: ToolContext, day: str, period: int, min_capacity: int = 0, room_type: str = "any") -> str:
    tt = _need_tt(ctx)
    pb = ctx.problem
    d = resolve_day(pb, day, ctx.now())
    if not 1 <= period <= pb.grid.n_periods:
        raise ToolError(f"period must be between 1 and {pb.grid.n_periods}.")
    busy = {pl.room_id for sid, pl in tt.items()
            if any(sl.day == d and sl.period == period - 1 for sl in pl.occupied(pb.session_by_id[sid].duration))}
    free = [r for rid, r in pb.rooms.items() if rid not in busy and r.capacity >= min_capacity
            and (room_type in ("", "any") or r.type == room_type)]
    when = f"{pb.grid.days[d]} P{period} ({pb.grid.period_labels[period - 1]})"
    if not free:
        return f"No matching room is free on {when}."
    return f"Free rooms on {when}: " + ", ".join(f"{r.name} ({r.type}, {r.capacity} seats)" for r in free)


def common_free_slots(ctx: ToolContext, sections: list[str] | None = None, teachers: list[str] | None = None) -> str:
    """Slots where every listed section and teacher is free (e.g. to fix a make-up class or meeting)."""
    tt = _need_tt(ctx)
    pb = ctx.problem
    who = [("section", n) for n in sections or []] + [("teacher", n) for n in teachers or []]
    if not who:
        raise ToolError("Give at least one section or teacher.")
    resolved = [(k, *resolve(pb, k, n)) for k, n in who]
    busy: set[tuple[int, int]] = set()
    for kind, eid, _ in resolved:
        for sid, pl in tt.items():
            if _matches(pb, tt, sid, kind, eid):
                busy |= {(sl.day, sl.period) for sl in pl.occupied(pb.session_by_id[sid].duration)}
        if kind == "teacher":
            busy |= {(sl.day, sl.period) for sl in pb.teachers[eid].unavailable_slots}
    g = pb.grid
    free = [(d, p) for d in range(g.n_days) for p in range(g.n_periods) if (d, p) not in busy]
    names = ", ".join(n for _, _, n in resolved)
    if not free:
        return f"There is no period in the week when all of {names} are free."
    by_day: dict[int, list[str]] = {}
    for d, p in free:
        by_day.setdefault(d, []).append(f"P{p + 1} ({g.period_labels[p]})")
    return f"Periods when {names} are all free:\n" + "\n".join(f"{g.days[d]}: {', '.join(v)}" for d, v in by_day.items())


def explain_class(ctx: ToolContext, course_code: str, section: str = "", lecture: int = 0) -> str:
    tt = _need_tt(ctx)
    out = []
    for sid in _find_sessions(ctx, course_code, section, lecture)[:3]:
        if sid not in tt:
            continue
        ex = explain_session(ctx.problem, tt, sid, ctx.csp_result)
        lines = [f"{ex.title}: placed at {ex.where}.", "Rules it satisfies:"] + [f"- {h}" for h in ex.hard]
        lines += ["How the search chose it:"] + [f"- {h}" for h in ex.search]
        lines.append(f"Soft-penalty contribution: {ex.soft_total:g}"
                     + ("".join(f"\n- {lab}: +{amt:g}. {why}" for lab, amt, why in ex.soft) if ex.soft else " (none)"))
        out.append("\n".join(lines))
    return "\n\n".join(out) or "That class is not in the timetable."


def timetable_summary(ctx: ToolContext) -> str:
    tt = _need_tt(ctx)
    pb = ctx.problem
    hv = check_hard(pb, tt)
    rep = soft_penalty(pb, tt)
    parts = [f"Timetable: {ctx.label or 'current'}",
             f"Sessions placed: {len(tt)}/{len(pb.sessions)}",
             f"Hard violations (clashes): {len(hv)}" + ("" if not hv else " - " + "; ".join(v.message for v in hv[:5])),
             f"Soft penalty: {rep.total:.1f}"]
    parts += [f"- {SOFT_LABELS[k]}: {v:g}" for k, v in rep.breakdown.items() if v]
    s = pb.summary()
    parts.append(f"Dataset: {s['sections']} sections, {s['teachers']} teachers, {s['rooms']} rooms, "
                 f"{s['courses']} courses, {s['slots']} slots a week")
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# Admin tools
# --------------------------------------------------------------------------- #
def _neighborhood(ctx: ToolContext):
    if ctx._neighborhood is None:
        from ..optimize.moves import Neighborhood
        ctx._neighborhood = Neighborhood(ctx.problem)
    return ctx._neighborhood


def _one_session(ctx: ToolContext, course_code: str, section: str, lecture: int) -> str:
    sids = _find_sessions(ctx, course_code, section, lecture)
    if len(sids) > 1:
        raise ToolError(f"{course_code} meets {len(sids)} times a week; say which one with lecture (1-{len(sids)}).")
    return sids[0]


def suggest_moves(ctx: ToolContext, course_code: str, section: str, lecture: int = 1) -> str:
    """Clash-free alternative placements for one class, best soft penalty first."""
    tt = _need_tt(ctx)
    pb = ctx.problem
    sid = _one_session(ctx, course_code, section, lecture)
    occ = Occupancy(pb, tt)
    base = soft_penalty(pb, tt).total
    options = []
    for p in _neighborhood(ctx).valid_placements(tt, occ, sid):
        trial = dict(tt)
        trial[sid] = p
        options.append((soft_penalty(pb, trial).total - base, p))
    options.sort(key=lambda x: x[0])
    if not options:
        return f"{pb.session_label(sid)} has no other clash-free slot."
    g = pb.grid
    rows = [f"{g.days[p.day]} P{p.period + 1} in {pb.rooms[p.room_id].name}: penalty {delta:+.1f}" for delta, p in options[:8]]
    return (f"{pb.session_label(sid)} is now at {g.label(tt[sid].slot)} in {pb.rooms[tt[sid].room_id].name}. "
            f"{len(options)} clash-free alternatives; the best:\n" + "\n".join(rows))


def move_class(ctx: ToolContext, course_code: str, section: str, lecture: int, day: str, period: int, room: str) -> str:
    """Move one class, only if the new slot keeps every hard constraint."""
    tt = _need_tt(ctx)
    pb = ctx.problem
    sid = _one_session(ctx, course_code, section, lecture)
    d = resolve_day(pb, day, ctx.now())
    rid, rname = resolve(pb, "room", room)
    new = Placement(d, period - 1, rid)
    if new not in _neighborhood(ctx).domain_set[sid]:
        raise ToolError(f"Not allowed: {rname} at {pb.grid.days[d]} P{period} breaks a unary rule "
                        "(room type, capacity, teacher availability, or the lab does not fit in the day).")
    occ = Occupancy(pb, tt)
    clashes = occ.clashes(pb.session_by_id[sid], new, ignore=(sid,))
    if clashes:
        who = ", ".join(pb.session_label(c.split(":", 1)[1]) for c in clashes)
        raise ToolError(f"Not allowed: it would clash with {who}.")
    before = soft_penalty(pb, tt).total
    old = tt[sid]
    tt[sid] = new
    assert not check_hard(pb, tt), "move_class must never create a clash"
    ctx.changed = True
    after = soft_penalty(pb, tt).total
    return (f"Moved {pb.session_label(sid)} from {pb.grid.label(old.slot)} to {pb.grid.label(Slot(d, period - 1))} "
            f"in {rname}. Still 0 clashes. Soft penalty {before:.1f} -> {after:.1f}.")


# --------------------------------------------------------------------------- #
# Tool registry: JSON schemas for Claude + dispatch
# --------------------------------------------------------------------------- #
_KIND = {"type": "string", "enum": ["section", "teacher", "room"],
         "description": "What the name refers to: a student section, a teacher or a room."}
_DAY = {"type": "string", "description": "Day name such as Mon or Monday, or 'today' / 'tomorrow'."}

TOOLS: dict[str, tuple[Callable, dict, bool]] = {
    # name: (function, input schema, admin_only)
    "list_entities": (list_entities, {
        "description": "List all sections, teachers, rooms or courses. Use it to find exact names.",
        "properties": {"kind": {"type": "string", "enum": ["section", "teacher", "room", "course"]}},
        "required": ["kind"]}, False),
    "get_schedule": (get_schedule, {
        "description": "Weekly (or one day's) classes of a section, teacher or room, with times, rooms and teachers.",
        "properties": {"kind": _KIND, "name": {"type": "string", "description": "e.g. BSCS-6C, Sheikh, Room-103"},
                       "day": {**_DAY, "description": "Optional. Leave empty for the whole week."}},
        "required": ["kind", "name"]}, False),
    "next_class": (next_class, {
        "description": "The class happening now and the next class for a section, teacher or room, from the current time.",
        "properties": {"kind": _KIND, "name": {"type": "string"}}, "required": ["kind", "name"]}, False),
    "find_free_rooms": (find_free_rooms, {
        "description": "Rooms that are free in one period of one day.",
        "properties": {"day": _DAY, "period": {"type": "integer", "description": "Period number starting at 1."},
                       "min_capacity": {"type": "integer", "description": "Optional minimum seats."},
                       "room_type": {"type": "string", "enum": ["any", "lecture", "lab"]}},
        "required": ["day", "period"]}, False),
    "common_free_slots": (common_free_slots, {
        "description": "Periods in the week when all the given sections and teachers are free, "
                       "for example to plan a make-up class or a meeting.",
        "properties": {"sections": {"type": "array", "items": {"type": "string"}},
                       "teachers": {"type": "array", "items": {"type": "string"}}},
        "required": []}, False),
    "explain_class": (explain_class, {
        "description": "Explain why a class is placed where it is: the hard rules it satisfies, how the CSP "
                       "search chose it (MRV, degree, LCV) and its soft-penalty contribution.",
        "properties": {"course_code": {"type": "string", "description": "e.g. CS-351"},
                       "section": {"type": "string", "description": "Optional section name."},
                       "lecture": {"type": "integer", "description": "Optional meeting number, 1-based."}},
        "required": ["course_code"]}, False),
    "timetable_summary": (timetable_summary, {
        "description": "Overall quality of the timetable: clashes, soft penalty breakdown and dataset size.",
        "properties": {}, "required": []}, False),
    "suggest_moves": (suggest_moves, {
        "description": "Admin: list clash-free alternative slots for one class with the change in soft penalty.",
        "properties": {"course_code": {"type": "string"}, "section": {"type": "string"},
                       "lecture": {"type": "integer", "description": "Meeting number, 1-based."}},
        "required": ["course_code", "section"]}, True),
    "move_class": (move_class, {
        "description": "Admin: move one class to a new day, period and room. Refused if it would break any hard "
                       "constraint. Only call this when the user explicitly asks to move a class.",
        "properties": {"course_code": {"type": "string"}, "section": {"type": "string"},
                       "lecture": {"type": "integer"}, "day": _DAY,
                       "period": {"type": "integer", "description": "Starting period, 1-based."},
                       "room": {"type": "string"}},
        "required": ["course_code", "section", "lecture", "day", "period", "room"]}, True),
}


def tool_specs(can_edit: bool) -> list[dict]:
    """Tool definitions in the Messages API format."""
    out = []
    for name, (_fn, spec, admin) in TOOLS.items():
        if admin and not can_edit:
            continue
        out.append({"name": name, "description": spec["description"],
                    "input_schema": {"type": "object", "properties": spec["properties"],
                                     "required": spec["required"], "additionalProperties": False}})
    return out


def run_tool(ctx: ToolContext, name: str, args: dict) -> tuple[str, bool]:
    """(result text, is_error). Never raises for bad input: errors go back to the caller as text."""
    if name not in TOOLS or (TOOLS[name][2] and not ctx.can_edit):
        return f"Unknown or unavailable tool '{name}'.", True
    fn, spec, _ = TOOLS[name]
    allowed = set(spec["properties"])
    args = {k: v for k, v in (args or {}).items() if k in allowed}
    missing = [k for k in spec["required"] if k not in args]
    if missing:
        return f"Missing input: {', '.join(missing)}.", True
    try:
        return fn(ctx, **args), False
    except ToolError as e:
        return str(e), True
    except (TypeError, ValueError) as e:
        return f"Invalid input for {name}: {e}", True

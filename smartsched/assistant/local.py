"""
Local (offline) brain of the assistant: a small rule-based agent.

It reads the question, spots the entities it mentions (sections, teachers, rooms, course codes,
days, periods) and a few intent keywords in English or Roman Urdu, then calls the same tools
Claude would. It needs no internet or API key, so the chatbot always works in a viva demo.
It is a *simple reflex agent* in AI terms: condition -> action rules, no learning.
"""
from __future__ import annotations

import re

from .tools import ToolContext, _norm, run_tool

CONCEPTS = {
    ("csp", "constraint satisfaction"):
        "A CSP has variables, domains and constraints. Here every class meeting is a variable, its domain is the "
        "(time slot, room) pairs it may use, and the constraints are rules such as 'a teacher cannot be in two "
        "places at once'. A solution gives every variable a value without breaking any constraint.",
    ("backtracking",):
        "Backtracking search places one class at a time. If a class has no legal slot left, it undoes the last "
        "choice and tries the next option.",
    ("mrv", "minimum remaining"):
        "MRV (minimum remaining values) picks next the class with the fewest legal (slot, room) options left. "
        "Hard classes go first, so dead ends show up early. On the large dataset it is what lets the search finish.",
    ("degree",):
        "The degree heuristic breaks MRV ties: it picks the class linked by constraints to the most unplaced "
        "classes (same teacher or same section).",
    ("lcv", "least constraining"):
        "LCV (least constraining value) tries first the slot that removes the fewest options from other classes.",
    ("forward checking", "forward-checking"):
        "Forward checking: after placing a class, remove the now-impossible options from its neighbours. If some "
        "class has no option left, backtrack at once instead of discovering it much later.",
    ("ac-3", "ac3", "arc consistency"):
        "AC-3 makes every constraint arc consistent: for each pair of linked classes it deletes values that have "
        "no compatible value on the other side. It can prove a problem impossible before search starts.",
    ("mac",):
        "MAC (maintaining arc consistency) runs AC-3 after every assignment during search, a stronger form of "
        "forward checking.",
    ("genetic", "ga ", " ga", "crossover", "mutation"):
        "The Genetic Algorithm keeps a population of clash-free timetables. It picks parents by tournament "
        "selection, combines them with crossover (then repairs any clash), mutates them with small moves, and "
        "keeps the best two (elitism). Fitness = 1 / (1 + soft penalty).",
    ("annealing", "sa ", " sa"):
        "Simulated Annealing changes one timetable with small clash-free moves. Worse moves are accepted with "
        "probability e^(-delta/T); the temperature T falls as T0 * alpha^k, so it explores early and settles later.",
    ("soft constraint", "penalty"):
        "Soft constraints are preferences: preferred teacher slots, few gaps in a section's day, not too many "
        "classes a day, few late classes, an even spread and rooms that fit. Each costs weight x amount; the sum "
        "is the soft penalty the optimizers minimise.",
    ("hard constraint",):
        "Hard constraints can never break: no teacher, room or section in two places at once, enough seats, the "
        "right room type, teachers only when available, labs in consecutive periods, and one meeting of a course a day.",
    ("agent",):
        "SmartSched has three agents: the CSP scheduler (a goal-based agent: its goal is a clash-free week), the "
        "GA/SA optimizer (a utility-based agent: it maximises fitness) and this assistant (Claude with tools when "
        "online, a simple reflex agent offline).",
}

HELP = (
    "I can answer questions about the timetable. Try:\n"
    "- \"BSCS-6C ki aaj ki classes\" or \"Monday schedule for BSCS-6C\"\n"
    "- \"Next class of Sheikh\"\n"
    "- \"Free rooms on Tuesday period 3\"\n"
    "- \"When are BSCS-6C and Sheikh both free?\"\n"
    "- \"Why is CS-351 on Monday?\"\n"
    "- \"How many clashes?\" or \"What is MRV?\""
)

DAY_WORDS = {"mon": "Mon", "monday": "Mon", "tue": "Tue", "tues": "Tue", "tuesday": "Tue", "wed": "Wed",
             "wednesday": "Wed", "thu": "Thu", "thur": "Thu", "thurs": "Thu", "thursday": "Thu", "fri": "Fri",
             "friday": "Fri", "sat": "Sat", "saturday": "Sat", "sun": "Sun", "sunday": "Sun",
             "today": "today", "aaj": "today", "tomorrow": "tomorrow", "kal": "tomorrow"}


def _mentions(ctx: ToolContext, text: str) -> dict:
    """Entities named in the text."""
    pb = ctx.problem
    low = text.lower()
    flat = _norm(text)
    words = re.findall(r"[a-z0-9]+", low)
    found: dict[str, list[str]] = {"section": [], "teacher": [], "room": [], "course": []}
    for s in pb.sections.values():
        full, short = _norm(s.name), _norm(s.name.split("-")[-1])
        if full in flat or (len(short) >= 2 and short in words):
            found["section"].append(s.name)
    for t in pb.teachers.values():
        parts = [w for w in re.findall(r"[a-z]+", t.name.lower()) if w not in ("dr", "mr", "ms", "mrs", "prof", "visiting")]
        if parts and (parts[-1] in words or _norm(t.name) in flat):
            found["teacher"].append(t.name)
    for r in pb.rooms.values():
        if _norm(r.name) in flat:
            found["room"].append(r.name)
    for code in sorted({c.code for c in pb.courses.values()}, key=len, reverse=True):
        n = _norm(code)
        if n in flat and not any(n in _norm(x) for x in found["course"]):
            found["course"].append(code)
    found["day"] = [DAY_WORDS[w] for w in words if w in DAY_WORDS][:1]
    m = re.search(r"\b(?:p|period|periods)\s*(\d)\b", low)
    found["period"] = [int(m.group(1))] if m else []
    return found


def answer(ctx: ToolContext, text: str) -> tuple[str, list[dict]]:
    """(reply, tool log) for one user message."""
    low = f" {text.lower()} "
    log: list[dict] = []

    def call(tool: str, **args) -> str:
        result, err = run_tool(ctx, tool, args)
        log.append({"tool": tool, "input": args, "output": result, "error": err})
        return result

    m = _mentions(ctx, text)
    day = m["day"][0] if m["day"] else ""
    who = [("section", n) for n in m["section"]] + [("teacher", n) for n in m["teacher"]] + \
          [("room", n) for n in m["room"]]

    if any(w in low for w in (" help", "madad", "what can you", "kya kar sakte")):
        return HELP, log
    if not who and not m["course"] and re.fullmatch(r"\s*(hi|hello|hey|salam|assalam[ou] ?alaikum|aoa)[\s!.]*", low):
        return "Assalam o Alaikum! " + HELP, log
    if any(w in low for w in ("free room", "empty room", "khali room", "room khali", "available room", "vacant")):
        if not (day and m["period"]):
            return "Tell me the day and period, for example: \"free rooms on Tuesday period 3\".", log
        return call("find_free_rooms", day=day, period=m["period"][0]), log
    if any(w in low for w in ("clash", "penalty", "summary", "quality", "kitne", "how good", "violation")) \
            and not m["course"]:
        return call("timetable_summary"), log
    if m["course"] and any(w in low for w in ("why", "kyun", "kyon", "explain", "reason", "wajah")):
        sec = m["section"][0] if m["section"] else ""
        return call("explain_class", course_code=m["course"][0], section=sec), log
    if len(who) >= 2 and any(w in low for w in ("free", "khali", "both", "dono", "meeting", "common", "make-up", "makeup")):
        return call("common_free_slots", sections=m["section"], teachers=m["teacher"]), log
    if who and any(w in low for w in ("next", "agli", "agla", "now", "abhi", "current")):
        kind, name = who[0]
        return call("next_class", kind=kind, name=name), log
    if who:
        kind, name = who[0]
        return call("get_schedule", kind=kind, name=name, day=day), log
    for keys, explanation in CONCEPTS.items():
        if any(k in low for k in keys):
            return explanation, log
    if m["course"]:
        return call("explain_class", course_code=m["course"][0]), log
    return ("I could not tell which section, teacher or room you mean. " + HELP), log


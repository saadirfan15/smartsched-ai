"""
Explainability: "why is this session in this slot and room?"

For one scheduled session we report
* the HARD constraints that restricted it (room type/capacity, teacher
  unavailability, lab length, same-course days, what else is busy nearby),
* how the CSP search chose it (domain size left when MRV picked it, degree,
  LCV rank), and whether the optimizer later moved it,
* the SOFT-penalty terms it contributes to.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .constraints import UNDERUSE_RATIO, session_soft_contributions
from .csp.solver import SolverResult
from .csp.variables import CSPModel
from .models import LAB, SOFT_LABELS, Problem, Timetable


@dataclass
class Explanation:
    session_id: str
    title: str
    where: str
    hard: list[str] = field(default_factory=list)
    search: list[str] = field(default_factory=list)
    soft: list[tuple[str, float, str]] = field(default_factory=list)  # (label, penalty, reason)

    @property
    def soft_total(self) -> float:
        return sum(x[1] for x in self.soft)

    def as_markdown(self) -> str:
        lines = [f"### {self.title}", f"**Placed at:** {self.where}", "", "**Hard constraints that shaped this choice**"]
        lines += [f"- {x}" for x in self.hard]
        lines += ["", "**How the search chose it**"] + [f"- {x}" for x in self.search]
        lines += ["", f"**Soft-penalty contribution: {self.soft_total:g}**"]
        lines += [f"- {lab}: +{amt:g} - {why}" for lab, amt, why in self.soft] or ["- none (no soft constraint violated)"]
        return "\n".join(lines)


def explain_session(
    problem: Problem,
    tt: Timetable,
    session_id: str,
    csp_result: SolverResult | None = None,
    model: CSPModel | None = None,
    weights: dict | None = None,
) -> Explanation:
    g = problem.grid
    s = problem.session_by_id[session_id]
    p = tt[session_id]
    course, teacher = problem.courses[s.course_id], problem.teachers[s.teacher_id]
    section, room = problem.sections[s.section_id], problem.rooms[p.room_id]
    model = model or CSPModel(problem)
    notes = model.domain_notes[session_id]
    occupied = p.occupied(s.duration)
    when = ", ".join(g.label(sl) for sl in occupied)

    ex = Explanation(
        session_id,
        problem.session_label(session_id),
        f"{when} in {room.name} - {teacher.name}, {section.name}",
    )

    # ---- Room: type + capacity (H4, H5) ---------------------------------
    eligible = [problem.rooms[r] for r in notes["rooms_ok"]]
    kind = "lab" if s.type == LAB else "lecture room"
    if len(eligible) == 1:
        ex.hard.append(f"{room.name} chosen because it is the only {kind} with capacity >= {section.student_count} "
                       f"({section.name} has {section.student_count} students).")
    else:
        names = ", ".join(f"{r.name} ({r.capacity})" for r in sorted(eligible, key=lambda r: r.capacity))
        ex.hard.append(f"Needs a {kind} seating >= {section.student_count}: {len(eligible)} of "
                       f"{notes['rooms_of_type']} {kind}s qualify - {names}. {room.name} (capacity {room.capacity}) is one of them.")
    # ---- Teacher availability (H6) -------------------------------------
    if teacher.unavailable_slots:
        ex.hard.append(f"{teacher.name} is unavailable in {len(teacher.unavailable_slots)} slot(s); "
                       f"{notes['starts_that_fit'] - notes['starts_available']} start time(s) were excluded for this session.")
    else:
        ex.hard.append(f"{teacher.name} has no unavailable slots.")
    # ---- Lab length (H7) ----------------------------------------------
    if s.duration > 1:
        ex.hard.append(f"Lab needs {s.duration} consecutive periods on the same day in the same room: "
                       f"P{p.period + 1}-P{p.period + s.duration} on {g.days[p.day]} in {room.name}.")
    # ---- Same-course days (H8) ----------------------------------------
    siblings = [o for o in tt if o != session_id and problem.session_by_id[o].course_id == s.course_id]
    if siblings:
        days = ", ".join(sorted({g.days[tt[o].day] for o in siblings}))
        ex.hard.append(f"The other session(s) of {course.code} are on {days}, so {g.days[p.day]} had to be a different day.")
    # ---- Clash constraints (H1-H3): what is busy around it -------------
    t_busy = sum(problem.session_by_id[o].duration for o, q in tt.items()
                 if o != session_id and problem.session_by_id[o].teacher_id == s.teacher_id)
    sec_busy = sum(problem.session_by_id[o].duration for o, q in tt.items()
                   if o != session_id and problem.session_by_id[o].section_id == s.section_id)
    room_busy = sum(problem.session_by_id[o].duration for o, q in tt.items() if o != session_id and q.room_id == p.room_id)
    ex.hard.append(f"No clash at this time: {teacher.name} teaches {t_busy} other period(s), {section.name} attends "
                   f"{sec_busy} other period(s) and {room.name} hosts {room_busy} other period(s) this week, none overlapping.")
    ex.hard.append(f"Unary constraints left {len(model.initial_domains[session_id])} of {notes['all_values']} "
                   f"(slot, room) values in its domain.")

    # ---- Search trace ---------------------------------------------------
    trace = csp_result.trace.get(session_id) if csp_result else None
    if trace:
        ex.search.append(f"Assigned {trace.order}{_ordinal(trace.order)} out of {len(problem.sessions)} sessions.")
        ex.search.append(f"MRV: {trace.remaining_values} legal value(s) were left in its domain when it was chosen "
                         f"(initial domain {trace.initial_domain}).")
        ex.search.append(f"Degree: it was linked by teacher/section/course constraints to {trace.degree} unassigned session(s).")
        if trace.lcv_score is not None:
            ex.search.append(f"LCV: the chosen value was ranked #{trace.value_rank}; it removed {trace.lcv_score} "
                             f"value(s) from neighbouring domains.")
        else:
            ex.search.append(f"Value order: the chosen value was #{trace.value_rank} tried (LCV off).")
        csp_tt = csp_result.timetable or {}
        if csp_tt.get(session_id) and csp_tt[session_id] != p:
            old = csp_tt[session_id]
            ex.search.append(f"The optimizer moved it from {g.short(old.slot)} {problem.rooms[old.room_id].name} "
                             f"(CSP placement) to reduce the soft penalty.")
    else:
        ex.search.append("No search trace available (timetable loaded or produced without the CSP solver).")

    # ---- Soft penalty -----------------------------------------------------
    ex.soft = [(SOFT_LABELS[k], amt, why) for k, amt, why in session_soft_contributions(problem, tt, session_id, weights)]
    if room.capacity > UNDERUSE_RATIO * section.student_count and len(eligible) == 1:
        ex.soft.append(("(note)", 0.0, "underuse is unavoidable: no smaller suitable room exists"))
    return ex


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")

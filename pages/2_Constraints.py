"""Constraints: hard constraints, soft weights, teacher availability grid."""
import pandas as pd
import streamlit as st

from smartsched.constraints import HARD_CONSTRAINTS, MAX_SESSIONS_PER_DAY, UNDERUSE_RATIO, soft_penalty
from smartsched.models import DEFAULT_WEIGHTS, SOFT_LABELS, Slot
from smartsched.ui import clear_results, page_header, setup_page

problem = setup_page("Constraints", "⚖️")
page_header("Constraints", "Rules that can never break, preferences that cost points, and when each teacher can teach.")

# --------------------------------------------------------------------------- #
st.markdown("### Hard constraints")
st.caption("Must always hold. Stage 1 (CSP) enforces them; GA and SA only make moves that keep them.")
HOW = {
    "teacher_clash": "Binary: constraint graph (forward checking / AC-3)",
    "room_clash": "Binary: constraint graph (forward checking / AC-3)",
    "section_clash": "Binary: constraint graph (forward checking / AC-3)",
    "capacity": "Unary: removed from the domain before search",
    "room_type": "Unary: removed from the domain before search",
    "teacher_unavailable": "Unary: removed from the domain before search",
    "lab_consecutive": "Encoding: one value = start slot + room for both periods",
    "same_course_day": "Binary: constraint graph (forward checking / AC-3)",
}
st.dataframe(pd.DataFrame([{"#": f"H{i}", "constraint": d, "how it is enforced": HOW[k]}
                           for i, (k, d, _f) in enumerate(HARD_CONSTRAINTS, 1)]), hide_index=True)

# --------------------------------------------------------------------------- #
st.markdown("### Soft-constraint weights")
st.caption(f"Penalty = Σ weight × amount. Section overload counts sessions above {MAX_SESSIONS_PER_DAY} a day; "
           f"room underuse means capacity > {UNDERUSE_RATIO:g}× section size; uneven spread uses the std-dev "
           f"of a section's periods per day.")
weights = dict(problem.weights)
cols = st.columns(4)
for i, (key, label) in enumerate(SOFT_LABELS.items()):
    weights[key] = cols[i % 4].number_input(label, min_value=0.0, max_value=100.0, step=0.5,
                                            value=float(weights.get(key, DEFAULT_WEIGHTS[key])), key=f"w_{key}")
b1, b2, _ = st.columns([1, 1, 4])
if b1.button("Apply weights", type="primary", width="stretch"):
    problem.weights = weights
    st.success("Weights updated. Re-run the optimizer to optimise for them.")
if b2.button("Reset to defaults", width="stretch"):
    problem.weights = dict(DEFAULT_WEIGHTS)
    for k in SOFT_LABELS:
        st.session_state.pop(f"w_{k}", None)
    st.rerun()

if st.session_state.final_tt is not None:
    rep_old = soft_penalty(problem, st.session_state.final_tt)
    rep_new = soft_penalty(problem, st.session_state.final_tt, weights)
    st.info(f"Current timetable penalty: {rep_old.total:g} with the applied weights, "
            f"{rep_new.total:g} with the weights shown above.")

# --------------------------------------------------------------------------- #
st.markdown("### Teacher availability & preferences")
st.caption("**Unavailable** is a hard constraint (never scheduled). **Preferred** is soft (penalised if "
           "not respected). Changing availability clears generated timetables.")
g = problem.grid
teacher_id = st.selectbox("Teacher", list(problem.teachers),
                          format_func=lambda t: f"{problem.teachers[t].name} ({t})")
teacher = problem.teachers[teacher_id]
unavail, pref = set(teacher.unavailable_slots), set(teacher.preferred_slots)
STATES = ["Available", "Preferred", "Unavailable"]
grid_df = pd.DataFrame(
    {day: ["Unavailable" if Slot(d, p) in unavail else "Preferred" if Slot(d, p) in pref else "Available"
           for p in range(g.n_periods)] for d, day in enumerate(g.days)},
    index=[f"P{p + 1} {lab}" for p, lab in enumerate(g.period_labels)],
)
edited = st.data_editor(
    grid_df, key=f"avail_{teacher_id}", width="stretch",
    column_config={day: st.column_config.SelectboxColumn(day, options=STATES, required=True) for day in g.days},
)


def _color(v: str) -> str:
    return {"Unavailable": "background-color:#7a2430;color:#ffe0e4",
            "Preferred": "background-color:#1f6f43;color:#d7ffe6"}.get(v, "")


with st.expander("Preview (colour-coded)"):
    st.dataframe(edited.style.map(_color), width="stretch")

n_teaching = sum(s.duration for s in problem.sessions if s.teacher_id == teacher_id)
c1, c2, c3 = st.columns(3)
c1.metric("Teaching periods / week", n_teaching)
c2.metric("Available slots", int((edited != "Unavailable").to_numpy().sum()))
c3.metric("Max periods / day", teacher.max_hours_per_day)
if st.button("Save availability", type="primary"):
    new_unavail, new_pref = [], []
    for d, day in enumerate(g.days):
        for p in range(g.n_periods):
            v = edited.iloc[p][day]
            if v == "Unavailable":
                new_unavail.append(Slot(d, p))
            elif v == "Preferred":
                new_pref.append(Slot(d, p))
    teacher.unavailable_slots, teacher.preferred_slots = new_unavail, new_pref
    clear_results()
    st.success(f"Saved availability for {teacher.name}.")
    st.rerun()

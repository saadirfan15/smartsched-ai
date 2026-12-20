"""Timetable View: colour-coded weekly grid per section / teacher / room, explanations, export."""
import streamlit as st

from smartsched.constraints import check_hard, soft_penalty
from smartsched.explain import explain_session
from smartsched.export import entities, export_csv, export_excel, export_pdf, flat_table
from smartsched.loader import save_timetable_sqlite
from smartsched.ui import DB_PATH, available_timetables, grid_frames, legend, setup_page, styled_grid

problem = setup_page("Timetable View", "🗓️")
st.title("🗓️ Timetable view")

options = available_timetables()
if not options:
    st.info("No timetable yet. Generate one on the **Generate** page first.")
    st.page_link("pages/3_Generate.py", label="Go to Generate", icon="⚡")
    st.stop()

top = st.columns([2, 1, 2])
which = top[0].selectbox("Timetable", list(options))
tt = options[which]
view = top[1].radio("View by", ["section", "teacher", "room"], horizontal=False, format_func=str.title)
ents = entities(problem, view)
entity_id = top[2].selectbox(view.title(), [e for e, _ in ents], format_func=dict(ents).get)

text, color, sids = grid_frames(problem, tt, view, entity_id)
in_view = [s for s in sids.to_numpy().ravel() if s]
hv = check_hard(problem, tt)
rep = soft_penalty(problem, tt)
m = st.columns(4)
m[0].metric("Hard violations", len(hv))
m[1].metric("Soft penalty", f"{rep.total:g}")
m[2].metric("Sessions placed", f"{len(tt)}/{len(problem.sessions)}")
m[3].metric(f"Sessions for this {view}", len(set(in_view)))
if hv:
    st.error(f"{len(hv)} hard violations: " + "; ".join(v.message for v in hv[:5]))

st.caption("Click a cell to see **why** that session is placed there.")
event = st.dataframe(
    styled_grid(text, color), key=f"grid_{which}_{view}_{entity_id}", on_select="rerun",
    selection_mode="single-cell", width="stretch", height=38 + 62 * problem.grid.n_periods,
    row_height=60,
    column_config={day: st.column_config.TextColumn(day, width=175) for day in problem.grid.days},
)
legend(problem, tt, in_view)

# --------------------------------------------------------------------------- #
# Explanation
# --------------------------------------------------------------------------- #
selected = None
cells = getattr(getattr(event, "selection", None), "cells", None) or []
if cells:
    row, col = cells[0]
    selected = sids.iloc[row][col] or None
unique = list(dict.fromkeys(in_view))
choice = st.selectbox("…or pick a session in this view", ["-"] + unique,
                      format_func=lambda s: s if s == "-" else f"{problem.grid.short(tt[s].slot)} · {problem.session_label(s)}")
if choice != "-":
    selected = choice

with st.container(border=True):
    if selected:
        csp_res = st.session_state.csp_result
        ex = explain_session(problem, tt, selected, csp_res)
        st.markdown(f"### 💡 {ex.title}")
        st.markdown(f"**Placed at:** {ex.where}")
        a, b = st.columns(2)
        with a:
            st.markdown("**Hard constraints that shaped this choice**")
            for line in ex.hard:
                st.markdown(f"- {line}")
        with b:
            st.markdown("**How the search chose it**")
            for line in ex.search:
                st.markdown(f"- {line}")
            st.markdown(f"**Soft-penalty contribution: {ex.soft_total:g}**")
            if ex.soft:
                for lab, amt, why in ex.soft:
                    st.markdown(f"- {lab}: **+{amt:g}**. {why}")
            else:
                st.markdown("- none: no soft constraint is violated by this session")
    else:
        st.caption("Select a timetable cell (or pick a session above) to see its explanation.")

# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
st.markdown("### Export")
e = st.columns(5)
fname = "smartsched_timetable"
e[0].download_button("⬇️ Excel (all views)", lambda: export_excel(problem, tt), f"{fname}.xlsx",
                     "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
e[1].download_button(f"⬇️ PDF (all {view}s)", lambda: export_pdf(problem, tt, views=(view,)), f"{fname}_{view}s.pdf",
                     "application/pdf", width="stretch")
e[2].download_button("⬇️ PDF (all views)", lambda: export_pdf(problem, tt, views=("section", "teacher", "room")),
                     f"{fname}_all.pdf", "application/pdf", width="stretch")
e[3].download_button("⬇️ CSV", lambda: export_csv(problem, tt), f"{fname}.csv", "text/csv", width="stretch")
if e[4].button("💾 Save to SQLite", width="stretch"):
    save_timetable_sqlite(DB_PATH, which, problem, tt)
    st.toast(f"Saved '{which}' to {DB_PATH.name}")

with st.expander("All sessions (table)"):
    st.dataframe(flat_table(problem, tt), hide_index=True, width="stretch")

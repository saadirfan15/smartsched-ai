"""Timetable View: the weekly board per section / teacher / room, explanations, utilisation and export."""
import streamlit as st

from smartsched.constraints import check_hard, soft_penalty
from smartsched.explain import explain_session
from smartsched.export import entities, export_csv, export_excel, export_pdf, flat_table, grid_cells
from smartsched.loader import load_published, publish_timetable, save_timetable_sqlite
from smartsched.ui import (DB_PATH, PUBLISHED_PATH, available_timetables, board, grid_frames, legend, page_header, setup_page,
                           styled_grid, utilisation_figure)

problem = setup_page("Timetable View", "🗓️")
page_header("Timetable View", "Browse the week for any section, teacher or room, and ask why a class sits where it does.")

options = available_timetables()
if not options:
    st.info("There is no timetable yet. Build one on the Generate page, then come back here.")
    st.page_link("pages/3_Generate.py", label="Go to Generate", icon=":material/bolt:")
    st.stop()

ss = st.session_state
ss.setdefault("explain_sid", None)

top = st.columns([2, 1.3, 2])
which = top[0].selectbox("Timetable", list(options))
tt = options[which]
view = top[1].segmented_control("View by", ["section", "teacher", "room"], default="section",
                                format_func=str.title, key="view_by") or "section"
ents = entities(problem, view)
entity_id = top[2].selectbox(view.title(), [e for e, _ in ents], format_func=dict(ents).get)

cells = grid_cells(problem, tt, view, entity_id)
in_view = list(dict.fromkeys(sid for (_d, _p), sids in sorted(cells.items()) for sid in sids))
hv = check_hard(problem, tt)
rep = soft_penalty(problem, tt)
m = st.columns(4)
m[0].metric("Clashes (hard violations)", len(hv))
m[1].metric("Soft penalty", f"{rep.total:.1f}")
m[2].metric("Sessions placed", f"{len(tt)}/{len(problem.sessions)}")
m[3].metric(f"Classes for this {view}", len(in_view))
if hv:
    st.error(f"{len(hv)} hard violations: " + "; ".join(v.message for v in hv[:5]))

# The selected class is shared by the board picker and the click grid.
selected = ss.explain_sid if ss.explain_sid in in_view else None
grid_key = f"grid_{which}_{view}_{entity_id}"


def _pick() -> None:
    ss.explain_sid = None if ss.pick == "-" else ss.pick


def _clicked() -> None:
    sel = getattr(ss.get(grid_key), "selection", None)
    picked = getattr(sel, "cells", None) or (sel.get("cells") if isinstance(sel, dict) else None)
    if picked:
        row, col = picked[0]
        ss.explain_sid = ss[f"{grid_key}_sids"].iloc[row][col] or None


tab_board, tab_click, tab_util, tab_all = st.tabs(["Board", "Click to explain", "Room utilisation", "All sessions"])

with tab_board:
    opts = ["-"] + in_view
    if ss.get("pick") not in opts or ss.get("pick") != (selected or "-"):
        ss.pick = selected or "-"
    st.selectbox("Explain a class", opts, key="pick", on_change=_pick,
                 format_func=lambda s: "Pick a class to highlight it and see why it is there" if s == "-"
                 else f"{problem.grid.short(tt[s].slot)}  {problem.session_label(s)}")
    board(problem, tt, view, entity_id, highlight=selected)
    st.markdown("<p class='board-cap'>Hover a class for its full title, slot, room and teacher. "
                "Labs span two periods.</p>", unsafe_allow_html=True)

with tab_click:
    text, color, sids = grid_frames(problem, tt, view, entity_id)
    ss[f"{grid_key}_sids"] = sids
    st.caption("Click any filled cell; the explanation appears below.")
    st.dataframe(
        styled_grid(text, color), key=grid_key, on_select=_clicked,
        selection_mode="single-cell", width="stretch", height=38 + 62 * problem.grid.n_periods, row_height=60,
        column_config={day: st.column_config.TextColumn(day, width=175) for day in problem.grid.days},
    )
    legend(problem, tt, in_view)

with tab_util:
    st.plotly_chart(utilisation_figure(problem, tt))
    st.caption("Share of all rooms in use in each period of the week, across every section.")

with tab_all:
    st.dataframe(flat_table(problem, tt), hide_index=True, width="stretch")

# --------------------------------------------------------------------------- #
# Explanation
# --------------------------------------------------------------------------- #
with st.container(border=True):
    if selected:
        ex = explain_session(problem, tt, selected, ss.csp_result)
        st.markdown(f"### Why {ex.title} is here")
        st.markdown(f"**Placed at:** {ex.where}")
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown("**Rules it satisfies**")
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
                st.markdown("- None. This class breaks no soft constraint.")
    else:
        st.caption("Pick a class on the Board tab, or click a cell on the Click to explain tab, "
                   "to see why it was placed there.")

# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
st.markdown("### Export")
e = st.columns(5)
fname = "smartsched_timetable"
e[0].download_button("Excel, all views", lambda: export_excel(problem, tt), f"{fname}.xlsx",
                     "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch",
                     icon=":material/table_view:", type="primary")
e[1].download_button(f"PDF, every {view}", lambda: export_pdf(problem, tt, views=(view,)), f"{fname}_{view}s.pdf",
                     "application/pdf", width="stretch", icon=":material/picture_as_pdf:")
e[2].download_button("PDF, all views", lambda: export_pdf(problem, tt, views=("section", "teacher", "room")),
                     f"{fname}_all.pdf", "application/pdf", width="stretch", icon=":material/picture_as_pdf:")
e[3].download_button("CSV", lambda: export_csv(problem, tt), f"{fname}.csv", "text/csv", width="stretch",
                     icon=":material/csv:")
if e[4].button("Save to database", width="stretch", icon=":material/save:"):
    save_timetable_sqlite(DB_PATH, which, problem, tt)
    st.toast(f"Saved '{which}' to {DB_PATH.name}")

# --------------------------------------------------------------------------- #
# Publish for students
# --------------------------------------------------------------------------- #
st.markdown("### Share with students")
with st.container(border=True):
    current = load_published(PUBLISHED_PATH)
    if current:
        st.markdown(f"Students currently see **{current[2]['label']}**, published "
                    f"{current[2]['published_at'].replace('T', ' ')}.")
    else:
        st.markdown("Nothing is published yet, so the student link shows a waiting message.")
    p1, p2 = st.columns([1, 2])
    if p1.button("Publish for students", type="primary", width="stretch", icon=":material/campaign:"):
        publish_timetable(PUBLISHED_PATH, problem, tt, which)
        st.toast(f"Published '{which}'. Students now see this timetable.")
        st.rerun()
    p2.markdown("Student link (no login, read-only): [/?view=student](/?view=student)  \n"
                "Each student picks their section; the link then remembers it, e.g. `/?view=student&section=BSCS6C`.")

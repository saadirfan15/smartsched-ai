"""Data Input: load samples, upload CSV/JSON, edit entities, save/load SQLite."""
import json

import pandas as pd
import streamlit as st

from smartsched.loader import (
    ENTITY_COLUMNS, load_json, load_sqlite, loads_json, problem_from_frames, problem_to_dict, problem_to_frames,
    read_csv_entity, save_sqlite,
)
from smartsched.models import SESSION_TYPES, TimeGrid
from smartsched.ui import DATA_DIR, DB_PATH, SAMPLES, set_problem, page_header, setup_page

problem = setup_page("Data Input", "📥")
page_header("Data Input", "The teachers, rooms, sections and courses the timetable is built from.")

# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
src1, src2, src3 = st.columns(3)
with src1.container(border=True):
    st.markdown("**Sample dataset**")
    choice = st.selectbox("Sample", list(SAMPLES), index=1, label_visibility="collapsed")
    if st.button("Load sample", type="primary", width="stretch"):
        size = SAMPLES[choice]
        set_problem(load_json(DATA_DIR / f"sample_{size}.json"), f"Sample {size}")
        st.rerun()
with src2.container(border=True):
    st.markdown("**Upload JSON**")
    up = st.file_uploader("Problem JSON", type=["json"], label_visibility="collapsed")
    if up is not None and st.button("Use uploaded JSON", width="stretch"):
        try:
            set_problem(loads_json(up.getvalue()), up.name)
            st.rerun()
        except Exception as exc:  # noqa: BLE001 - show any parsing problem to the user
            st.error(f"Could not read {up.name}: {exc}")
with src3.container(border=True):
    st.markdown("**SQLite storage**")
    b1, b2 = st.columns(2)
    if b1.button("Save to DB", width="stretch"):
        save_sqlite(problem, DB_PATH)
        st.toast(f"Saved to {DB_PATH.name}")
    if b2.button("Load from DB", width="stretch", disabled=not DB_PATH.exists()):
        set_problem(load_sqlite(DB_PATH), "SQLite database")
        st.rerun()
    st.download_button("Download JSON", json.dumps(problem_to_dict(problem), indent=2),
                       file_name="smartsched_problem.json", mime="application/json", width="stretch")

with st.expander("Upload CSV files (one per entity)"):
    st.caption("Columns: " + " · ".join(f"**{k}**: {', '.join(v)}" for k, v in ENTITY_COLUMNS.items()))
    st.caption("Slot lists are written like `Mon-1; Tue-3` (day-period, periods start at 1).")
    ups = {k: st.file_uploader(f"{k}.csv", type=["csv"], key=f"csv_{k}") for k in ENTITY_COLUMNS}
    if st.button("Import CSVs", disabled=not any(ups.values())):
        frames = problem_to_frames(problem)
        try:
            for k, f in ups.items():
                if f is not None:
                    frames[k] = read_csv_entity(f, k)
            set_problem(problem_from_frames(frames, problem.grid, "CSV import", problem.weights), "CSV import")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Import failed: {exc}")

# --------------------------------------------------------------------------- #
# Editors
# --------------------------------------------------------------------------- #
st.markdown("### Edit data")
st.caption("Edit cells directly, add rows at the bottom, or delete rows. Then press **Apply changes**.")
frames = problem_to_frames(problem)
tab_t, tab_r, tab_s, tab_c, tab_g = st.tabs(["Teachers", "Rooms", "Sections", "Courses", "Time grid"])
cc = st.column_config
with tab_t:
    ed_t = st.data_editor(frames["teachers"], num_rows="dynamic", width="stretch", key="ed_teachers",
                          column_config={
                              "max_hours_per_day": cc.NumberColumn("max periods/day", min_value=1, max_value=12, step=1),
                              "unavailable_slots": cc.TextColumn("unavailable slots", width="large"),
                              "preferred_slots": cc.TextColumn("preferred slots", width="large"),
                          })
    st.caption("Tip: availability is easier to edit as a grid on the **Constraints** page.")
with tab_r:
    ed_r = st.data_editor(frames["rooms"], num_rows="dynamic", width="stretch", key="ed_rooms",
                          column_config={"type": cc.SelectboxColumn("type", options=list(SESSION_TYPES), required=True),
                                         "capacity": cc.NumberColumn("capacity", min_value=1, step=1)})
with tab_s:
    ed_s = st.data_editor(frames["sections"], num_rows="dynamic", width="stretch", key="ed_sections",
                          column_config={"student_count": cc.NumberColumn("students", min_value=1, step=1)})
with tab_c:
    ed_c = st.data_editor(frames["courses"], num_rows="dynamic", width="stretch", key="ed_courses",
                          column_config={
                              "teacher_id": cc.SelectboxColumn("teacher_id", options=list(ed_t["id"].dropna())),
                              "section_id": cc.SelectboxColumn("section_id", options=list(ed_s["id"].dropna())),
                              "type": cc.SelectboxColumn("type", options=list(SESSION_TYPES), required=True),
                              "sessions_per_week": cc.NumberColumn("sessions/week", min_value=1, max_value=7, step=1),
                              "duration_slots": cc.NumberColumn("duration (slots)", min_value=1, max_value=4, step=1),
                          })
with tab_g:
    st.caption("Configurable time grid (default 5 days x 6 periods). Changing it clears generated timetables.")
    days_txt = st.text_input("Days (comma separated)", ", ".join(problem.grid.days))
    periods_txt = st.text_area("Periods (one per line)", "\n".join(problem.grid.period_labels), height=170)

if st.button("Apply changes", type="primary"):
    new_grid = TimeGrid(days=[d.strip() for d in days_txt.split(",") if d.strip()],
                        period_labels=[p.strip() for p in periods_txt.splitlines() if p.strip()])
    edited = {"teachers": ed_t, "rooms": ed_r, "sections": ed_s, "courses": ed_c}
    errors = []
    ids = {k: set(df["id"].dropna().astype(str)) for k, df in edited.items()}
    for k, df in edited.items():
        dup = df["id"].dropna()[df["id"].dropna().duplicated()]
        if len(dup):
            errors.append(f"Duplicate {k} ids: {', '.join(map(str, dup))}")
    for rec in ed_c.dropna(subset=["id"]).to_dict("records"):
        if str(rec["teacher_id"]) not in ids["teachers"]:
            errors.append(f"Course {rec['id']}: unknown teacher '{rec['teacher_id']}'")
        if str(rec["section_id"]) not in ids["sections"]:
            errors.append(f"Course {rec['id']}: unknown section '{rec['section_id']}'")
    if errors:
        for e in errors:
            st.error(e)
    else:
        try:
            new_pb = problem_from_frames(edited, new_grid, problem.name, problem.weights)
            set_problem(new_pb, f"{st.session_state.dataset_label} (edited)")
            st.success("Changes applied. Generated timetables were cleared.")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not apply changes: {exc}")

st.markdown("### Sessions (CSP variables)")
st.caption("Each course meets `sessions_per_week` times. Every meeting is one variable of the CSP.")
st.dataframe(pd.DataFrame([
    {"session": s.id, "label": problem.session_label(s.id), "teacher": problem.teachers[s.teacher_id].name,
     "section": problem.sections[s.section_id].name, "type": s.type, "duration": s.duration}
    for s in problem.sessions
]), width="stretch", hide_index=True, height=260)

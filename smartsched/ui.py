"""
Shared Streamlit helpers: session state, sidebar, styling and small widgets.
Every page calls `setup_page(...)` first.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from .constraints import check_hard, soft_penalty
from .export import course_color, grid_cells
from .loader import load_json
from .models import Problem, Timetable

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "smartsched.db"
SAMPLES = {"Small (~10 courses)": "small", "Medium (~40 courses)": "medium", "Large (~100 courses)": "large"}

CSS = """
<style>
  .block-container {padding-top: 2rem; max-width: 1400px;}
  [data-testid="stSidebar"] .brand {font-size: 1.45rem; font-weight: 700; letter-spacing: .2px; margin-bottom: 0;}
  [data-testid="stSidebar"] .tag {opacity: .7; font-size: .85rem; margin-top: 0;}
  .pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.8rem; font-weight:600;}
  .pill.ok {background:#1f6f43; color:#d7ffe6;}
  .pill.bad {background:#7a2430; color:#ffe0e4;}
  .pill.info {background:#2b3a67; color:#dfe6ff;}
  .legend span {display:inline-block; margin:0 10px 6px 0; padding:2px 8px; border-radius:6px; color:#111; font-size:.8rem;}
</style>
"""


def load_group() -> dict:
    try:
        return json.loads((ROOT / "group.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"project": "SmartSched AI", "course": "AI Theory (PBL)", "class": "BSCS 6th-C", "members": []}


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
def init_state() -> None:
    ss = st.session_state
    if "problem" not in ss:
        ss.problem = load_json(DATA_DIR / "sample_medium.json")
        ss.dataset_label = "Sample medium"
    ss.setdefault("csp_result", None)
    ss.setdefault("opt_results", {})  # name -> OptimizerResult
    ss.setdefault("final_tt", None)
    ss.setdefault("final_label", None)
    ss.setdefault("benchmark", None)


def set_problem(problem: Problem, label: str) -> None:
    """Replace the working problem and drop results that no longer apply."""
    st.session_state.problem = problem
    st.session_state.dataset_label = label
    clear_results()


def clear_results() -> None:
    st.session_state.csp_result = None
    st.session_state.opt_results = {}
    st.session_state.final_tt = None
    st.session_state.final_label = None


def available_timetables() -> dict[str, Timetable]:
    ss = st.session_state
    out: dict[str, Timetable] = {}
    if ss.final_tt is not None:
        out[f"Final ({ss.final_label})"] = ss.final_tt
    if ss.csp_result is not None and ss.csp_result.solved:
        out["CSP solution (before optimisation)"] = ss.csp_result.timetable
    for name, res in ss.opt_results.items():
        out[name] = res.timetable
    return out


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
def setup_page(title: str, icon: str = "🗓️") -> Problem:
    st.set_page_config(page_title=f"{title} · SmartSched AI", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    sidebar()
    return st.session_state.problem


def sidebar() -> None:
    g = load_group()
    ss = st.session_state
    with st.sidebar:
        st.markdown(f"<p class='brand'>🗓️ {g.get('project', 'SmartSched AI')}</p>"
                    "<p class='tag'>Constraint-based intelligent timetable generator</p>", unsafe_allow_html=True)
        st.caption(f"{g.get('course', '')} · {g.get('class', '')}")
        if g.get("instructor"):
            st.caption(f"Instructor: {g['instructor']}")
        if g.get("group") or g.get("members"):
            with st.expander(g.get("group") or "Group", expanded=False):
                for m in g.get("members", []):
                    st.markdown(f"- {m}")
        st.divider()
        pb: Problem = ss.problem
        st.markdown(f"**Dataset:** {ss.get('dataset_label', pb.name)}")
        s = pb.summary()
        c1, c2 = st.columns(2)
        c1.metric("Courses", s["courses"])
        c2.metric("Sessions", s["sessions"])
        c1.metric("Teachers", s["teachers"])
        c2.metric("Rooms", s["rooms"])
        st.divider()
        if ss.final_tt is not None:
            hv = len(check_hard(pb, ss.final_tt))
            pen = soft_penalty(pb, ss.final_tt).total
            cls = "ok" if hv == 0 else "bad"
            st.markdown(f"<span class='pill {cls}'>{hv} hard violations</span> "
                        f"<span class='pill info'>soft penalty {pen:g}</span>", unsafe_allow_html=True)
            st.caption(f"Timetable: {ss.final_label}")
        else:
            st.caption("No timetable yet. Open **Generate** to create one.")


def soft_table(problem: Problem, timetables: dict[str, Timetable]) -> pd.DataFrame:
    """Soft-penalty breakdown, one column per timetable."""
    from .models import SOFT_LABELS

    cols = {}
    for name, tt in timetables.items():
        rep = soft_penalty(problem, tt)
        cols[name] = {**{SOFT_LABELS[k]: v for k, v in rep.breakdown.items()}, "TOTAL": rep.total}
    return pd.DataFrame(cols).round(2)


# --------------------------------------------------------------------------- #
# Colour-coded timetable grid
# --------------------------------------------------------------------------- #
def compact_text(problem: Problem, tt: Timetable, sid: str, view: str) -> str:
    """Short grid label: course code + what the view does not already fix (full titles are in the legend)."""
    s = problem.session_by_id[sid]
    code = problem.courses[s.course_id].code
    room = problem.rooms[tt[sid].room_id].name
    section = problem.sections[s.section_id].name
    teacher = problem.teachers[s.teacher_id].name.split(" (")[0].split()[-1]  # surname keeps cells short
    detail = {"section": [room, teacher], "teacher": [section, room], "room": [section, teacher]}[view]
    return " · ".join([code] + detail)


def grid_frames(problem: Problem, tt: Timetable, view: str, entity_id: str):
    """(text DataFrame, colour DataFrame, session-id DataFrame) for one entity's week."""
    g = problem.grid
    cells = grid_cells(problem, tt, view, entity_id)
    index = [f"P{p + 1}  {lab}" for p, lab in enumerate(g.period_labels)]
    text, color, sids = {}, {}, {}
    for d, day in enumerate(g.days):
        t_col, c_col, s_col = [], [], []
        for p in range(g.n_periods):
            here = cells.get((d, p), [])
            t_col.append("  |  ".join(compact_text(problem, tt, sid, view) for sid in here))
            c_col.append(course_color(problem.course_of(here[0]).code) if here else "")
            s_col.append(here[0] if here else "")
        text[day], color[day], sids[day] = t_col, c_col, s_col
    return (pd.DataFrame(text, index=index), pd.DataFrame(color, index=index), pd.DataFrame(sids, index=index))


def styled_grid(text: pd.DataFrame, color: pd.DataFrame):
    def css(_):
        return color.map(lambda c: f"background-color: {c}; color: #111; font-weight: 600" if c else "")

    return text.style.apply(css, axis=None)


def legend(problem: Problem, tt: Timetable, sids: list[str]) -> None:
    codes = {}
    for sid in sids:
        c = problem.course_of(sid)
        codes[c.code] = c.title
    html = "".join(f"<span style='background:{course_color(code)}'>{code} {title}</span>"
                   for code, title in sorted(codes.items()))
    st.markdown(f"<div class='legend'>{html}</div>", unsafe_allow_html=True)

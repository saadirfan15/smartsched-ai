"""
Shared Streamlit helpers: session state, sidebar, styling and small widgets.
Every page calls `setup_page(...)` first.
"""
from __future__ import annotations

import json
from html import escape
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
PUBLISHED_PATH = DATA_DIR / "published.json"  # what the Student View shows
SAMPLES = {"Small (~10 courses)": "small", "Medium (~40 courses)": "medium", "Large (~100 courses)": "large"}

CSS = """
<style>
  /* Type: one family (Archivo); width carries the personality.
     Headings run wide, timetable cells run narrow. */
  .block-container {padding-top: 3rem; padding-bottom: 4rem; max-width: 1360px;}
  h1, h2, h3, h4 {font-stretch: 118%; letter-spacing: -.01em; color: #18233A;}
  h1 {font-weight: 850 !important;}
  h3 {font-weight: 750 !important; margin-top: 1.4rem !important;}

  /* Page header: title, one-line lede, ruled underline (like a register page) */
  .ph {margin: 0 0 1.4rem 0; padding-bottom: .9rem; border-bottom: 2px solid #18233A;}
  .ph h1 {font-size: 2.35rem; line-height: 1.05; margin: 0; padding: 0;}
  .ph p {margin: .45rem 0 0 0; max-width: 68ch; color: #4A5672; font-size: 1.02rem;}

  /* Metrics read like entries on a ruled card */
  [data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #D5DBE4; border-left: 4px solid #2346D3;
                            border-radius: 6px; padding: .7rem .9rem;}
  [data-testid="stMetricValue"] {font-stretch: 104%; font-weight: 800; color: #18233A; font-size: 1.7rem;}
  [data-testid="stMetricLabel"] p {color: #4A5672; font-weight: 600;}
  [data-testid="stSidebar"] [data-testid="stMetric"] {background: #22304D; border-color: #2E3D5C;
                            border-left-color: #8FA8FF; padding: .45rem .6rem;}
  [data-testid="stSidebar"] [data-testid="stMetricValue"] {color: #FFFFFF; font-size: 1.35rem;}
  [data-testid="stSidebar"] [data-testid="stMetricLabel"] p {color: #AEB8CC;}

  /* Sidebar brand */
  .brand {font-stretch: 125%; font-weight: 900; font-size: 1.55rem; line-height: 1; margin: 0; color: #FFFFFF;}
  .brand-sub {color: #AEB8CC; font-size: .86rem; margin: .35rem 0 0 0;}
  .side-label {color: #AEB8CC; font-size: .8rem; margin: 0 0 .25rem 0;}
  .side-value {color: #FFFFFF; font-weight: 700; margin: 0 0 .6rem 0;}
  .pill {display:inline-block; padding:3px 10px; border-radius:999px; font-size:.8rem; font-weight:700; margin: 0 4px 4px 0;}
  .pill.ok {background:#1E8E5A; color:#FFFFFF;}
  .pill.bad {background:#C2413B; color:#FFFFFF;}
  .pill.info {background:#2346D3; color:#FFFFFF;}

  /* Primary buttons: royal blue ink */
  .stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {font-weight: 700; font-stretch: 110%;}

  /* ---------------------------------------------------------------- *
   * Timetable board: CSS grid, one column per day, one row per period.
   * A session is one block spanning its duration (labs span 2 rows).
   * ---------------------------------------------------------------- */
  .board {display: grid; gap: 0; background: #FFFFFF; border: 1px solid #C9D1DD; border-radius: 8px;
          overflow: hidden; box-shadow: 0 1px 0 #C9D1DD, 0 10px 30px -18px rgba(24,35,58,.45);}
  .board .dh {grid-row: 1; background: #18233A; color: #FFFFFF; font-weight: 800; font-stretch: 118%;
              padding: .55rem .7rem; font-size: .95rem;}
  .board .corner {grid-row: 1; grid-column: 1; background: #18233A;}
  .board .pl {grid-column: 1; padding: .5rem .6rem; border-top: 1px solid #E3E8EF; background: #F7F9FC;
              display: flex; flex-direction: column; justify-content: center;}
  .board .pl b {font-stretch: 118%; font-size: .95rem; color: #18233A;}
  .board .pl span {font-stretch: 75%; font-size: .78rem; color: #5B6782;}
  .board .cell {border-top: 1px solid #E3E8EF; border-left: 1px solid #E3E8EF;
                background-image: repeating-linear-gradient(0deg, transparent 0 13px, #F3F5F9 13px 14px);}
  .board .blk {margin: 4px; border-radius: 5px; background: var(--t); border-left: 5px solid var(--c);
               padding: .38rem .5rem; overflow: hidden; display: flex; flex-direction: column; gap: 1px;
               min-width: 0; position: relative; z-index: 1;}
  .board .blk .code {font-weight: 850; font-stretch: 112%; font-size: .9rem; color: #18233A; white-space: nowrap;}
  .board .blk .ttl {font-stretch: 78%; font-size: .82rem; color: #26334F; white-space: nowrap;
                    overflow: hidden; text-overflow: ellipsis;}
  .board .blk .meta {font-stretch: 72%; font-size: .78rem; color: #4A5672; white-space: nowrap;
                     overflow: hidden; text-overflow: ellipsis; margin-top: auto;}
  .board .blk .lab {position: absolute; top: .35rem; right: .45rem; font-size: .7rem; font-weight: 800;
                    color: var(--c); font-stretch: 110%;}
  .board .blk.clash {outline: 2px dashed #C2413B; outline-offset: -2px;}
  .board .blk.on {box-shadow: 0 0 0 3px #FFD84D, 0 0 0 5px #18233A; z-index: 2;}
  .board .blk.dim {opacity: .38;}
  .board-cap {color: #5B6782; font-size: .88rem; margin: .5rem 0 0 0;}
  @media (max-width: 760px) {.board .blk .ttl {display: none;} .board .dh {font-size: .8rem; padding: .5rem .3rem;}}

  .legend span {display:inline-block; margin:0 8px 6px 0; padding:3px 9px 3px 7px; border-radius:4px;
                color:#18233A; font-size:.82rem; background: var(--t); border-left: 4px solid var(--c);}

  /* Home hero */
  .hero h1 {font-size: clamp(2.4rem, 5.2vw, 4.4rem); font-stretch: 125%; font-weight: 900; line-height: .95;
            margin: 0 0 .6rem 0; padding: 0; color: #18233A;}
  .hero p {font-size: 1.15rem; max-width: 58ch; color: #3A4763; margin: 0 0 1.1rem 0;}
  .steps {display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0;
          border-top: 2px solid #18233A; margin-top: .6rem;}
  .steps div {padding: .8rem .9rem .9rem 0; border-right: 1px solid #D5DBE4; margin-right: .9rem;}
  .steps div:last-child {border-right: 0;}
  .steps b {display: block; font-stretch: 118%; font-weight: 800; margin-bottom: .2rem;}
  .steps b i {font-style: normal; color: #2346D3; margin-right: .35rem;}
  .steps span {color: #4A5672; font-size: .9rem;}
  @media (prefers-reduced-motion: no-preference) {
    .board.reveal .blk {animation: drop .45s cubic-bezier(.2,.7,.2,1) both; animation-delay: var(--d);}
    @keyframes drop {from {opacity: 0; transform: translateY(-6px) scale(.97);} to {opacity: 1; transform: none;}}
  }
  /* Student View: today's agenda and the now / next strip */
  .nownext {display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin: .2rem 0 1.2rem 0;}
  .nn {background: #FFFFFF; border: 1px solid #D5DBE4; border-radius: 8px; padding: .9rem 1rem; border-left: 6px solid var(--c, #2346D3);}
  .nn small {display: block; color: #5B6782; font-weight: 700; margin-bottom: .25rem;}
  .nn b {display: block; font-stretch: 112%; font-weight: 850; font-size: 1.25rem; color: #18233A;}
  .nn span {color: #3A4763;}
  .nn.live {background: #18233A; border-color: #18233A;}
  .nn.live small {color: #FFD84D;} .nn.live b {color: #FFFFFF;} .nn.live span {color: #C9D2E4;}
  .agenda {list-style: none; margin: 0; padding: 0; border-top: 2px solid #18233A;}
  .agenda li {display: grid; grid-template-columns: 118px 1fr; gap: 14px; padding: .7rem 0; border-bottom: 1px solid #D5DBE4;}
  .agenda .t {font-stretch: 112%; font-weight: 800; color: #18233A;}
  .agenda .t span {display: block; font-weight: 500; font-stretch: 85%; color: #5B6782; font-size: .85rem;}
  .agenda .c {border-left: 5px solid var(--c); padding-left: .7rem;}
  .agenda .c b {font-stretch: 108%;} .agenda .c span {display: block; color: #4A5672; font-size: .9rem;}
  .agenda li.done {opacity: .5;}
  .agenda li.live .t {color: #2346D3;}
  .empty-day {background: #FFFFFF; border: 1px dashed #C9D1DD; border-radius: 8px; padding: 1rem; color: #4A5672;}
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
    st.set_page_config(page_title=f"{title} | SmartSched AI", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    sidebar()
    return st.session_state.problem


def is_student_mode() -> bool:
    """True for the read-only student link (/?view=student). Sticky for the browser session."""
    if st.query_params.get("view") == "student":
        st.session_state.student_mode = True
    return bool(st.session_state.get("student_mode"))


def student_setup(title: str = "My timetable") -> None:
    """Page setup for the read-only Student View: styling only, no admin sidebar or session data."""
    st.set_page_config(page_title=f"{title} | SmartSched AI", page_icon="🗓️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, lede: str = "") -> None:
    """Large page title with a one-line description and a ruled underline."""
    lede_html = f"<p>{lede}</p>" if lede else ""
    st.markdown(f"<div class='ph'><h1>{escape(title)}</h1>{lede_html}</div>", unsafe_allow_html=True)


def sidebar() -> None:
    g = load_group()
    ss = st.session_state
    with st.sidebar:
        st.markdown(f"<p class='brand'>{escape(g.get('project', 'SmartSched AI'))}</p>"
                    f"<p class='brand-sub'>{escape(g.get('course', ''))}, {escape(g.get('class', ''))}</p>",
                    unsafe_allow_html=True)
        if g.get("instructor"):
            st.caption(f"Instructor: {g['instructor']}")
        if g.get("group") or g.get("members"):
            with st.expander(g.get("group") or "Group members", expanded=False):
                for m in g.get("members", []):
                    st.markdown(f"- {m}")
        st.divider()
        pb: Problem = ss.problem
        st.markdown(f"<p class='side-label'>Dataset</p><p class='side-value'>"
                    f"{escape(ss.get('dataset_label', pb.name))}</p>", unsafe_allow_html=True)
        s = pb.summary()
        c1, c2 = st.columns(2)
        c1.metric("Courses", s["courses"])
        c2.metric("Sessions", s["sessions"])
        c1.metric("Teachers", s["teachers"])
        c2.metric("Rooms", s["rooms"])
        st.divider()
        st.markdown("<p class='side-label'>Timetable</p>", unsafe_allow_html=True)
        if ss.final_tt is not None:
            hv = len(check_hard(pb, ss.final_tt))
            pen = soft_penalty(pb, ss.final_tt).total
            cls = "ok" if hv == 0 else "bad"
            st.markdown(f"<p class='side-value'>{escape(ss.final_label)}</p>"
                        f"<span class='pill {cls}'>{hv} clashes</span>"
                        f"<span class='pill info'>penalty {pen:.1f}</span>", unsafe_allow_html=True)
        else:
            st.caption("None yet. Open Generate to build one.")


def soft_table(problem: Problem, timetables: dict[str, Timetable]) -> pd.DataFrame:
    """Soft-penalty breakdown, one column per timetable."""
    from .models import SOFT_LABELS

    cols = {}
    for name, tt in timetables.items():
        rep = soft_penalty(problem, tt)
        cols[name] = {**{SOFT_LABELS[k]: v for k, v in rep.breakdown.items()}, "TOTAL": rep.total}
    return pd.DataFrame(cols).round(2)


# --------------------------------------------------------------------------- #
# Colours
# --------------------------------------------------------------------------- #
def tint(hex_color: str, amount: float = 0.2) -> str:
    """Mix a colour with white: `amount` of the colour, the rest white (keeps dark text readable)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    mix = lambda c: round(255 - (255 - c) * amount)  # noqa: E731
    return f"#{mix(r):02X}{mix(g):02X}{mix(b):02X}"


def _surname(name: str) -> str:
    return name.split(" (")[0].split()[-1]


# --------------------------------------------------------------------------- #
# Timetable board (HTML): the main way a timetable is shown
# --------------------------------------------------------------------------- #
def board_html(problem: Problem, tt: Timetable, view: str, entity_id: str,
               highlight: str | None = None, reveal: bool = False, dim: bool = True) -> str:
    """Weekly board for one section / teacher / room as a CSS grid.

    Each session is one block placed at (day column, first period row) and spanning `duration`
    rows, so a 2-period lab is drawn as a single tall block. Two sessions in the same cell
    (only possible in an invalid timetable) are drawn with a dashed red outline.
    """
    from .export import _matches  # same filter the exporters use

    g = problem.grid
    parts = [f"<div class='board{' reveal' if reveal else ''}' style='grid-template-columns: 96px "
             f"repeat({g.n_days}, minmax(0, 1fr)); grid-template-rows: auto repeat({g.n_periods}, 78px)'>",
             "<div class='corner'></div>"]
    for d, day in enumerate(g.days):
        parts.append(f"<div class='dh' style='grid-column:{d + 2}'>{escape(day)}</div>")
    for p, lab in enumerate(g.period_labels):
        parts.append(f"<div class='pl' style='grid-row:{p + 2}'><b>P{p + 1}</b><span>{escape(lab)}</span></div>")
        for d in range(g.n_days):
            parts.append(f"<div class='cell' style='grid-column:{d + 2}; grid-row:{p + 2}'></div>")

    mine = [sid for sid in tt if _matches(problem, tt, sid, view, entity_id)]
    starts: dict[tuple[int, int], int] = {}
    for sid in mine:
        pl = tt[sid]
        starts[(pl.day, pl.period)] = starts.get((pl.day, pl.period), 0) + 1
    order = sorted(mine, key=lambda s: (tt[s].day, tt[s].period))
    for i, sid in enumerate(order):
        s = problem.session_by_id[sid]
        c = problem.courses[s.course_id]
        pl = tt[sid]
        base = course_color(c.code)
        room = problem.rooms[pl.room_id].name
        teacher = _surname(problem.teachers[s.teacher_id].name)
        section = problem.sections[s.section_id].name
        meta = {"section": f"{room}, {teacher}", "teacher": f"{section}, {room}", "room": f"{section}, {teacher}"}[view]
        cls = "blk"
        if starts[(pl.day, pl.period)] > 1:
            cls += " clash"
        if highlight:
            cls += " on" if sid == highlight else (" dim" if dim else "")
        title = f"{c.code} {c.title} | {problem.grid.label(pl.slot)} | {room} | {problem.teachers[s.teacher_id].name}"
        lab = "<span class='lab'>Lab</span>" if s.type == "lab" else ""
        parts.append(
            f"<div class='{cls}' title='{escape(title, quote=True)}' style='grid-column:{pl.day + 2}; "
            f"grid-row:{pl.period + 2} / span {s.duration}; --c:{base}; --t:{tint(base, .22)}; --d:{i * 35}ms'>"
            f"{lab}<span class='code'>{escape(c.code)}</span><span class='ttl'>{escape(c.title)}</span>"
            f"<span class='meta'>{escape(meta)}</span></div>")
    parts.append("</div>")
    return "".join(parts)


def board(problem: Problem, tt: Timetable, view: str, entity_id: str, **kw) -> None:
    st.markdown(board_html(problem, tt, view, entity_id, **kw), unsafe_allow_html=True)


def preview_timetable(problem: Problem):
    """A quick MRV + forward-checking solve for the home page preview (cached per dataset)."""
    from .csp.solver import BacktrackingSolver, SolverConfig

    ss = st.session_state
    key = (id(problem), len(problem.sessions))
    if ss.get("_preview_key") != key:
        cfg = SolverConfig(use_lcv=False, ac3_preprocess=False, time_limit=5)
        ss._preview = BacktrackingSolver(problem, cfg).solve()
        ss._preview_key = key
    return ss._preview


def utilisation_figure(problem: Problem, tt: Timetable):
    """Heatmap: share of rooms busy in every (period, day) cell of the week."""
    import plotly.graph_objects as go

    from .charts import style

    g = problem.grid
    busy = [[0] * g.n_days for _ in range(g.n_periods)]
    for sid, pl in tt.items():
        for sl in pl.occupied(problem.session_by_id[sid].duration):
            busy[sl.period][sl.day] += 1
    n = max(len(problem.rooms), 1)
    z = [[round(100 * v / n) for v in row] for row in busy]
    fig = go.Figure(go.Heatmap(
        z=z, x=g.days, y=[f"P{p + 1} {lab}" for p, lab in enumerate(g.period_labels)],
        colorscale=[[0, "#F3F5F9"], [0.5, "#9DB0F2"], [1, "#2346D3"]], zmin=0, zmax=100,
        text=[[f"{v}%" for v in row] for row in z], texttemplate="%{text}", hovertemplate="%{x} %{y}: %{z}% of rooms busy<extra></extra>",
        colorbar=dict(title="Rooms busy %", thickness=12)))
    fig.update_yaxes(autorange="reversed")
    return style(fig, "Room utilisation across the week", "", "")


# --------------------------------------------------------------------------- #
# Click-to-explain grid (st.dataframe with single-cell selection)
# --------------------------------------------------------------------------- #
def compact_text(problem: Problem, tt: Timetable, sid: str, view: str) -> str:
    """Short grid label: course code + what the view does not already fix (full titles are in the legend)."""
    s = problem.session_by_id[sid]
    code = problem.courses[s.course_id].code
    room = problem.rooms[tt[sid].room_id].name
    section = problem.sections[s.section_id].name
    teacher = _surname(problem.teachers[s.teacher_id].name)
    detail = {"section": [room, teacher], "teacher": [section, room], "room": [section, teacher]}[view]
    return ", ".join([code] + detail)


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
        return color.map(lambda c: f"background-color: {tint(c, .3)}; color: #18233A; font-weight: 600; "
                                   f"border-left: 4px solid {c}" if c else "")

    return text.style.apply(css, axis=None)


def legend(problem: Problem, tt: Timetable, sids: list[str]) -> None:
    codes = {}
    for sid in sids:
        c = problem.course_of(sid)
        codes[c.code] = c.title
    html = "".join(f"<span style='--c:{course_color(code)}; --t:{tint(course_color(code), .22)}'>"
                   f"<b>{escape(code)}</b> {escape(title)}</span>"
                   for code, title in sorted(codes.items()))
    st.markdown(f"<div class='legend'>{html}</div>", unsafe_allow_html=True)

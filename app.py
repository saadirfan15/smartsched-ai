"""
SmartSched AI - Streamlit entry point (home page).

    streamlit run app.py
"""
import streamlit as st

from smartsched.constraints import HARD_CONSTRAINTS
from smartsched.export import entities
from smartsched.ui import board, is_student_mode, preview_timetable, setup_page

STEPS = [
    ("Data Input", "Load a sample, upload CSV or JSON, or edit the tables."),
    ("Constraints", "Tune soft-constraint weights and mark when teachers are available."),
    ("Generate", "Pick heuristics and an optimizer, then build the timetable."),
    ("Timetable View", "Browse each section, teacher or room and ask why a class sits where it does."),
    ("Benchmark", "Compare search with and without heuristics, and GA against SA."),
]


def home() -> None:
    problem = setup_page("Home")
    ss = st.session_state

    st.markdown(
        "<div class='hero'><h1>Timetables that never double-book.</h1>"
        "<p>SmartSched AI places every class into a weekly grid so no teacher, room or section is ever in two "
        "places at once. Then it rearranges the week to respect teacher preferences and keep students' days "
        "compact.</p></div>", unsafe_allow_html=True)
    b1, b2, _ = st.columns([1.2, 1.2, 4])
    b1.page_link("pages/3_Generate.py", label="Generate a timetable", icon=":material/bolt:")
    b2.page_link("pages/1_Data_Input.py", label="Load or edit data", icon=":material/upload_file:")

    # ---- Live board: the generated timetable, or a quick MRV + FC solve as a preview ----
    if ss.final_tt is not None:
        tt, note = ss.final_tt, f"Your current timetable ({ss.final_label})."
    else:
        res = preview_timetable(problem)
        tt = res.timetable if res.solved else None
        stats = res.stats
        note = (f"Solved just now by MRV + forward checking: {len(tt)} sessions placed in {stats.time_s:.2f} s "
                f"with {stats.backtracks} backtracks." if tt else "No clash-free timetable exists for this dataset.")
    if tt:
        sections = entities(problem, "section")
        names = dict(sections)
        default = next((i for i, (_k, v) in enumerate(sections) if "6C" in v), 0)
        sec = st.selectbox("Section", [k for k, _ in sections], index=default, format_func=names.get,
                           key="home_section")
        board(problem, tt, "section", sec, reveal=True)
        st.markdown(f"<p class='board-cap'>{note} Hover a class for its full details.</p>", unsafe_allow_html=True)
    else:
        st.warning(note)

    # ---- How it works: the five pages are a real sequence ----
    st.markdown("### How it works")
    st.markdown("<div class='steps'>" + "".join(
        f"<div><b><i>{i}</i>{t}</b><span>{d}</span></div>" for i, (t, d) in enumerate(STEPS, 1)) + "</div>",
        unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("### Stage 1: find a clash-free week")
        st.markdown(
            "A **constraint satisfaction** search. Every class meeting is a variable; its domain is the "
            "(time slot, room) pairs allowed by capacity, room type, teacher availability and lab length.\n\n"
            "- Backtracking search with undo\n"
            "- MRV picks the hardest class first, degree breaks ties, LCV orders the slots\n"
            "- Forward checking, AC-3 and MAC prune impossible choices early")
    with c2:
        st.markdown("### Stage 2: make it a good week")
        st.markdown(
            "**Optimisation** of soft constraints such as preferred slots, gaps, daily load and late classes. "
            "Every move keeps the timetable clash-free.\n\n"
            "- Genetic Algorithm: tournament selection, crossover with repair, mutation, elitism\n"
            "- Simulated Annealing: neighbour moves with geometric cooling T = T0·αᵏ\n"
            "- Fitness = 1 / (1 + penalty), and every cell can explain why it is there")

    st.markdown("### Current dataset")
    s = problem.summary()
    cols = st.columns(6)
    for col, key in zip(cols, ["courses", "sessions", "teachers", "rooms", "sections", "slots"]):
        col.metric(key.title(), s[key])

    with st.expander(f"The {len(HARD_CONSTRAINTS)} rules a timetable can never break"):
        for i, (_key, desc, _fn) in enumerate(HARD_CONSTRAINTS, 1):
            st.markdown(f"**H{i}.** {desc}")


STUDENT = "pages/6_Student_View.py"
ASSISTANT = "pages/7_Assistant.py"

if is_student_mode():
    # Read-only link for students and teachers (/?view=student): no admin pages.
    st.navigation([st.Page(STUDENT, title="My timetable", icon=":material/school:", default=True),
                   st.Page(ASSISTANT, title="Ask SmartSched", icon=":material/forum:")],
                  position="top").run()
else:
    pages = {
        "Build": [
            st.Page(home, title="Home", icon=":material/home:", default=True),
            st.Page("pages/1_Data_Input.py", title="Data Input", icon=":material/upload_file:"),
            st.Page("pages/2_Constraints.py", title="Constraints", icon=":material/rule:"),
            st.Page("pages/3_Generate.py", title="Generate", icon=":material/bolt:"),
            st.Page("pages/4_Timetable_View.py", title="Timetable View", icon=":material/calendar_view_week:"),
            st.Page("pages/5_Benchmark.py", title="Benchmark", icon=":material/leaderboard:"),
        ],
        "Share": [st.Page(STUDENT, title="Student View", icon=":material/school:"),
                  st.Page(ASSISTANT, title="Assistant", icon=":material/forum:")],
    }
    st.navigation(pages).run()

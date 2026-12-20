"""
SmartSched AI - Streamlit entry point (home page).

    streamlit run app.py
"""
import streamlit as st

from smartsched.constraints import HARD_CONSTRAINTS
from smartsched.ui import setup_page


def home() -> None:
    problem = setup_page("Home")

    st.title("SmartSched AI")
    st.subheader("Constraint-based intelligent university timetable generator")
    st.markdown(
        "Universities still build class timetables by hand. It takes days and still ends in clashes: "
        "the same teacher or room booked twice, overlapping classes for a section, wasted rooms. "
        "SmartSched AI generates a **clash-free weekly timetable** automatically, then **optimises it** "
        "for teacher and student preferences."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Stage 1: CSP solver (hard constraints)")
        st.markdown(
            "- **Variables:** one per course session  \n"
            "- **Domains:** (slot, room) pairs allowed by capacity, room type, teacher availability and lab length  \n"
            "- **Search:** recursive backtracking with undo  \n"
            "- **Heuristics:** MRV, with the degree heuristic as tie-breaker, and LCV value ordering  \n"
            "- **Inference:** forward checking, AC-3 preprocessing and optional MAC"
        )
    with c2:
        st.markdown("#### Stage 2: Optimizer (soft constraints)")
        st.markdown(
            "- **Genetic Algorithm:** tournament selection (k=3), uniform or day-based crossover with repair, "
            "relocate/swap mutation, elitism  \n"
            "- **Simulated Annealing:** valid neighbour moves, geometric cooling T = T0·αᵏ  \n"
            "- **Objective:** weighted soft penalty; fitness = 1 / (1 + penalty)  \n"
            "- **Explainability:** every timetable cell can say *why* it is there"
        )

    st.markdown("#### Workflow")
    steps = st.columns(5)
    for col, (title, text) in zip(steps, [
        ("1 · Data Input", "Load a sample, upload CSV/JSON or edit tables. Save to SQLite."),
        ("2 · Constraints", "Review hard constraints, tune soft weights, mark teacher availability."),
        ("3 · Generate", "Toggle heuristics, pick GA and/or SA, and generate."),
        ("4 · Timetable View", "Colour-coded grids per section, teacher or room; click a cell for its explanation; export."),
        ("5 · Benchmark", "Compare CSP with and without heuristics, GA and SA on all datasets."),
    ]):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)

    st.markdown("#### Current dataset")
    s = problem.summary()
    cols = st.columns(6)
    for col, key in zip(cols, ["courses", "sessions", "teachers", "rooms", "sections", "slots"]):
        col.metric(key.title(), s[key])

    with st.expander(f"Hard constraints enforced ({len(HARD_CONSTRAINTS)})"):
        for i, (_key, desc, _fn) in enumerate(HARD_CONSTRAINTS, 1):
            st.markdown(f"**H{i}.** {desc}")

    st.page_link("pages/3_Generate.py", label="Generate a timetable →", icon="⚡")


pages = [
    st.Page(home, title="Home", icon="🏠", default=True),
    st.Page("pages/1_Data_Input.py", title="Data Input", icon="📥"),
    st.Page("pages/2_Constraints.py", title="Constraints", icon="⚖️"),
    st.Page("pages/3_Generate.py", title="Generate", icon="⚡"),
    st.Page("pages/4_Timetable_View.py", title="Timetable View", icon="🗓️"),
    st.Page("pages/5_Benchmark.py", title="Benchmark", icon="📊"),
]
st.navigation(pages).run()

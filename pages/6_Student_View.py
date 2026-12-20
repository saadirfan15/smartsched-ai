"""
Student View: the read-only timetable that students and teachers open.

No login: a timetable is not secret, and every student only needs to pick their section.
It shows the timetable the admin *published* (data/published.json), never the admin's
work in progress. Open it with  http://localhost:8501/?view=student  to hide the admin pages.
The chosen section is kept in the URL (…&section=BSCS6C), so a student can bookmark their own link.
"""
from datetime import datetime
from html import escape

import streamlit as st

from smartsched.agenda import now_and_next, today_items, week_items
from smartsched.export import course_color, entities, export_pdf
from smartsched.loader import load_published
from smartsched.ui import PUBLISHED_PATH, board, is_student_mode, page_header, setup_page, student_setup

student_mode = is_student_mode()
if student_mode:
    student_setup()
    st.query_params["view"] = "student"
else:
    setup_page("Student View")

published = load_published(PUBLISHED_PATH)
if published is None:
    page_header("My timetable")
    if student_mode:
        st.info("The timetable has not been published yet. Please check again later.")
    else:
        st.info("Nothing is published yet. Generate a timetable, then press Publish for students "
                "on the Timetable View page.")
        st.page_link("pages/4_Timetable_View.py", label="Go to Timetable View",
                     icon=":material/calendar_view_week:")
    st.stop()

problem, tt, meta = published
when = meta["published_at"].replace("T", " ")
page_header("My timetable", f"Pick your section to see your week. Published {escape(when)}.")

# ---- Who is looking: a student (by section) or a teacher (by name). Kept in the URL. ----
qp = st.query_params
c1, c2 = st.columns([1, 2.4])
role = c1.segmented_control("I am a", ["Student", "Teacher"],
                            default="Teacher" if "teacher" in qp else "Student", key="role") or "Student"
view = "section" if role == "Student" else "teacher"
ents = entities(problem, view)
ids = [e for e, _ in ents]
param = qp.get(view)
entity_id = c2.selectbox("Your section" if view == "section" else "Your name", ids,
                         index=ids.index(param) if param in ids else 0, format_func=dict(ents).get)
for other in ("section", "teacher"):
    if other != view and other in qp:
        del qp[other]
qp[view] = entity_id
name = dict(ents)[entity_id]

items = week_items(problem, tt, view, entity_id)
now = datetime.now()
current, upcoming = now_and_next(items, now)


def describe(c) -> tuple[str, str, str]:
    """(course line, detail line, colour) for one class."""
    s = problem.session_by_id[c.session_id]
    course = problem.courses[s.course_id]
    room = problem.rooms[tt[c.session_id].room_id].name
    who = (problem.teachers[s.teacher_id].name if view == "section" else problem.sections[s.section_id].name)
    kind = "Lab" if s.type == "lab" else "Lecture"
    return f"{course.code} {course.title}", f"{kind} in {room}, {who}", course_color(course.code)


def when_text(c) -> str:
    day = problem.grid.days[c.day]
    if c.start is None:
        return f"{day}, period {c.period + 1}"
    prefix = "Today" if c.weekday == now.weekday() else day
    return f"{prefix} {c.start:%H:%M}-{c.end:%H:%M}"


# ---- Now / next strip ----
cards = []
if current:
    title, detail, col = describe(current)
    cards.append(f"<div class='nn live' style='--c:{col}'><small>Happening now, until {current.end:%H:%M}</small>"
                 f"<b>{escape(title)}</b><span>{escape(detail)}</span></div>")
if upcoming:
    title, detail, col = describe(upcoming)
    cards.append(f"<div class='nn' style='--c:{col}'><small>Next class: {escape(when_text(upcoming))}</small>"
                 f"<b>{escape(title)}</b><span>{escape(detail)}</span></div>")
week_periods = sum(c.duration for c in items)
cards.append(f"<div class='nn' style='--c:#18233A'><small>This week</small><b>{len(items)} classes</b>"
             f"<span>{week_periods} periods across {len({c.day for c in items})} days</span></div>")
st.markdown(f"<div class='nownext'>{''.join(cards)}</div>", unsafe_allow_html=True)

# ---- Today's agenda + the week board ----
left, right = st.columns([1, 2.6], gap="large")
with left:
    st.markdown(f"### Today, {now:%A}")
    todays = today_items(items, now)
    if not todays:
        st.markdown(f"<div class='empty-day'>No classes for {escape(name)} today.</div>", unsafe_allow_html=True)
    else:
        rows = []
        for c in todays:
            title, detail, col = describe(c)
            state = ""
            if c.end and now.time() >= c.end:
                state = "done"
            elif current is c:
                state = "live"
            t = f"{c.start:%H:%M}<span>to {c.end:%H:%M}</span>" if c.start else f"P{c.period + 1}"
            rows.append(f"<li class='{state}'><div class='t'>{t}</div><div class='c' style='--c:{col}'>"
                        f"<b>{escape(title)}</b><span>{escape(detail)}</span></div></li>")
        st.markdown(f"<ul class='agenda'>{''.join(rows)}</ul>", unsafe_allow_html=True)

with right:
    st.markdown(f"### Week for {escape(name)}")
    board(problem, tt, view, entity_id, highlight=current.session_id if current else None, dim=False)

st.download_button(f"Download {name} timetable (PDF)",
                   lambda: export_pdf(problem, tt, views=(view,), only=entity_id),
                   f"timetable_{name.replace(' ', '_')}.pdf", "application/pdf",
                   icon=":material/picture_as_pdf:", type="primary")
st.caption("Bookmark this page: the link remembers your selection.")

"""Student View support: publishing, today's agenda, now / next class and single-entity PDF export."""
from datetime import datetime, time

from smartsched.agenda import now_and_next, today_items, week_items, weekday_of
from smartsched.export import export_pdf
from smartsched.loader import load_published, publish_timetable

TUE_0830 = datetime(2026, 12, 22, 8, 30)   # a Tuesday, during period 1
WED_1200 = datetime(2026, 12, 23, 12, 0)   # a Wednesday, after BSCS-6C's only class that day
SUN = datetime(2026, 12, 20, 10, 0)        # a Sunday, no classes


def test_publish_round_trip(tmp_path, tiny, tiny_valid):
    path = tmp_path / "published.json"
    assert load_published(path) is None
    meta = publish_timetable(path, tiny, tiny_valid, "Final (SA)")
    problem, tt, loaded_meta = load_published(path)
    assert tt == tiny_valid
    assert loaded_meta == meta and meta["label"] == "Final (SA)"
    assert set(problem.session_by_id) == set(tiny.session_by_id)


def test_weekday_matching():
    assert weekday_of("Mon") == 0 and weekday_of("thursday") == 3 and weekday_of("Day 1") is None


def test_week_items_cover_lab_duration(tiny, tiny_valid):
    items = week_items(tiny, tiny_valid, "section", "S2")
    lab = next(c for c in items if c.session_id == "D#1")
    assert lab.duration == 2 and lab.start == time(11, 0) and lab.end == time(14, 0)


def test_now_and_next_during_a_class(tiny, tiny_valid):
    items = week_items(tiny, tiny_valid, "section", "S1")
    current, upcoming = now_and_next(items, TUE_0830)
    assert current.session_id == "A#1"
    assert upcoming.session_id == "B#1"
    assert [c.session_id for c in today_items(items, TUE_0830)] == ["A#1", "B#1"]


def test_next_class_wraps_to_next_week(tiny, tiny_valid):
    items = week_items(tiny, tiny_valid, "section", "S1")
    current, upcoming = now_and_next(items, WED_1200)
    assert current is None and upcoming.session_id == "A#1"   # next Tuesday


def test_no_classes_today(tiny, tiny_valid):
    items = week_items(tiny, tiny_valid, "section", "S1")
    assert today_items(items, SUN) == []
    assert now_and_next(items, SUN)[1].session_id == "A#1"


def test_pdf_for_one_section_is_smaller(tiny, tiny_valid):
    one = export_pdf(tiny, tiny_valid, views=("section",), only="S1")
    both = export_pdf(tiny, tiny_valid, views=("section",))
    assert one.startswith(b"%PDF") and one.count(b"/Type /Page\n") < both.count(b"/Type /Page\n") or len(one) < len(both)

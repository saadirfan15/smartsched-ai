"""
Agenda helpers for the Student View: today's classes, the class running now and the next one.

Period labels look like "08:00-09:30". Days are matched to the calendar by their first three
letters ("Mon", "Monday" and "mon" all mean Monday), so custom time grids keep working.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time

from .export import _matches
from .models import Problem, Timetable

WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


@dataclass
class ClassItem:
    session_id: str
    day: int            # index into problem.grid.days
    weekday: int | None  # 0 = Monday, None if the day name is not a weekday
    start: time | None
    end: time | None
    period: int
    duration: int


def _parse_range(label: str) -> tuple[time | None, time | None]:
    try:
        a, b = (x.strip() for x in label.split("-", 1))
        return time.fromisoformat(a), time.fromisoformat(b)
    except ValueError:
        return None, None


def weekday_of(day_name: str) -> int | None:
    key = day_name.strip().lower()[:3]
    return WEEKDAYS.index(key) if key in WEEKDAYS else None


def week_items(problem: Problem, tt: Timetable, view: str, entity_id: str) -> list[ClassItem]:
    """Every class of one section / teacher / room, in week order."""
    g = problem.grid
    items = []
    for sid, pl in tt.items():
        if not _matches(problem, tt, sid, view, entity_id):
            continue
        dur = problem.session_by_id[sid].duration
        start, _ = _parse_range(g.period_labels[pl.period])
        _, end = _parse_range(g.period_labels[min(pl.period + dur - 1, g.n_periods - 1)])
        items.append(ClassItem(sid, pl.day, weekday_of(g.days[pl.day]), start, end, pl.period, dur))
    return sorted(items, key=lambda c: (c.day, c.period))


def today_items(items: list[ClassItem], now: datetime) -> list[ClassItem]:
    return [c for c in items if c.weekday == now.weekday()]


def now_and_next(items: list[ClassItem], now: datetime) -> tuple[ClassItem | None, ClassItem | None]:
    """(class running now, next class to start), looking ahead through the week and wrapping around."""
    timed = [c for c in items if c.weekday is not None and c.start and c.end]
    if not timed:
        return None, None
    current = next((c for c in timed if c.weekday == now.weekday() and c.start <= now.time() < c.end), None)

    def minutes_until(c: ClassItem) -> int:
        days = (c.weekday - now.weekday()) % 7
        delta = days * 1440 + (c.start.hour * 60 + c.start.minute) - (now.hour * 60 + now.minute)
        return delta if delta > 0 else delta + 7 * 1440

    upcoming = min((c for c in timed if c is not current), key=minutes_until, default=None)
    return current, upcoming

"""
Loading and saving problem instances.

Supported formats
* JSON   - the canonical format of the sample datasets (data/*.json)
* CSV    - one CSV per entity type (teachers / rooms / sections / courses);
           the UI also uses the same pandas DataFrames for `st.data_editor`
* SQLite - persistent storage for the Streamlit app (problem + saved timetables)

Slots are written as compact strings such as "Mon-1" (Monday, first period)
and slot lists as "Mon-1; Tue-3".
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

from .models import (
    DEFAULT_WEIGHTS,
    Course,
    Placement,
    Problem,
    Room,
    Section,
    Teacher,
    TimeGrid,
    Timetable,
)

ENTITY_COLUMNS = {
    "teachers": ["id", "name", "max_hours_per_day", "unavailable_slots", "preferred_slots"],
    "rooms": ["id", "name", "capacity", "type"],
    "sections": ["id", "name", "student_count"],
    "courses": [
        "id", "code", "title", "teacher_id", "section_id",
        "type", "sessions_per_week", "duration_slots",
    ],
}


# --------------------------------------------------------------------------- #
# Slot-list helpers
# --------------------------------------------------------------------------- #
def _slots_to_text(grid: TimeGrid, slots) -> str:
    return "; ".join(grid.short(s) for s in slots)


def _text_to_slots(grid: TimeGrid, value) -> list:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, list):
        items = value
    else:
        items = [x for x in str(value).replace(",", ";").split(";")]
    return [grid.parse(x) for x in items if str(x).strip()]


# --------------------------------------------------------------------------- #
# JSON
# --------------------------------------------------------------------------- #
def problem_to_dict(problem: Problem) -> dict:
    g = problem.grid
    return {
        "name": problem.name,
        "grid": {"days": g.days, "periods": g.period_labels},
        "weights": dict(problem.weights),
        "teachers": [
            {
                "id": t.id,
                "name": t.name,
                "max_hours_per_day": t.max_hours_per_day,
                "unavailable_slots": [g.short(s) for s in t.unavailable_slots],
                "preferred_slots": [g.short(s) for s in t.preferred_slots],
            }
            for t in problem.teachers.values()
        ],
        "rooms": [vars(r).copy() for r in problem.rooms.values()],
        "sections": [vars(s).copy() for s in problem.sections.values()],
        "courses": [vars(c).copy() for c in problem.courses.values()],
    }


def problem_from_dict(data: dict) -> Problem:
    grid_data = data.get("grid", {})
    grid = TimeGrid(
        days=list(grid_data.get("days", TimeGrid().days)),
        period_labels=list(grid_data.get("periods", TimeGrid().period_labels)),
    )
    teachers = {
        t["id"]: Teacher(
            id=str(t["id"]),
            name=t.get("name", t["id"]),
            max_hours_per_day=int(t.get("max_hours_per_day", 4)),
            unavailable_slots=_text_to_slots(grid, t.get("unavailable_slots", [])),
            preferred_slots=_text_to_slots(grid, t.get("preferred_slots", [])),
        )
        for t in data.get("teachers", [])
    }
    rooms = {
        r["id"]: Room(str(r["id"]), r.get("name", r["id"]), int(r["capacity"]), r.get("type", "lecture"))
        for r in data.get("rooms", [])
    }
    sections = {
        s["id"]: Section(str(s["id"]), s.get("name", s["id"]), int(s["student_count"]))
        for s in data.get("sections", [])
    }
    courses = {
        c["id"]: Course(
            id=str(c["id"]),
            code=c.get("code", c["id"]),
            title=c.get("title", c["id"]),
            teacher_id=str(c["teacher_id"]),
            section_id=str(c["section_id"]),
            type=c.get("type", "lecture"),
            sessions_per_week=int(c.get("sessions_per_week", 2)),
            duration_slots=int(c.get("duration_slots", 1)),
        )
        for c in data.get("courses", [])
    }
    weights = dict(DEFAULT_WEIGHTS)
    weights.update({k: float(v) for k, v in data.get("weights", {}).items()})
    return Problem(
        name=data.get("name", "Untitled"),
        grid=grid,
        teachers=teachers,
        rooms=rooms,
        sections=sections,
        courses=courses,
        weights=weights,
    )


def load_json(path: str | Path) -> Problem:
    with open(path, encoding="utf-8") as fh:
        return problem_from_dict(json.load(fh))


def loads_json(text: str | bytes) -> Problem:
    return problem_from_dict(json.loads(text))


def save_json(problem: Problem, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(problem_to_dict(problem), fh, indent=2)


# --------------------------------------------------------------------------- #
# DataFrames / CSV (used by the Data Input page)
# --------------------------------------------------------------------------- #
def problem_to_frames(problem: Problem) -> dict[str, pd.DataFrame]:
    d = problem_to_dict(problem)
    frames = {}
    for key, cols in ENTITY_COLUMNS.items():
        rows = d[key]
        if key == "teachers":
            rows = [
                {**r, "unavailable_slots": "; ".join(r["unavailable_slots"]),
                 "preferred_slots": "; ".join(r["preferred_slots"])}
                for r in rows
            ]
        frames[key] = pd.DataFrame(rows, columns=cols)
    return frames


def problem_from_frames(
    frames: dict[str, pd.DataFrame],
    grid: TimeGrid | None = None,
    name: str = "Custom",
    weights: dict | None = None,
) -> Problem:
    """Build a Problem from four DataFrames (rows with an empty id are skipped)."""
    grid = grid or TimeGrid()
    data: dict = {
        "name": name,
        "grid": {"days": grid.days, "periods": grid.period_labels},
        "weights": weights or dict(DEFAULT_WEIGHTS),
    }
    for key in ENTITY_COLUMNS:
        df = frames.get(key, pd.DataFrame(columns=ENTITY_COLUMNS[key]))
        records = []
        for rec in df.to_dict("records"):
            if rec.get("id") is None or str(rec.get("id")).strip() in ("", "nan", "None"):
                continue
            records.append({k: v for k, v in rec.items() if not (isinstance(v, float) and pd.isna(v))})
        data[key] = records
    return problem_from_dict(data)


def read_csv_entity(file_or_path, entity: str) -> pd.DataFrame:
    """Read one entity CSV and check that the required columns are present."""
    df = pd.read_csv(file_or_path)
    df.columns = [c.strip() for c in df.columns]
    required = [c for c in ENTITY_COLUMNS[entity] if c not in ("unavailable_slots", "preferred_slots")]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{entity} CSV is missing columns: {missing}")
    for c in ENTITY_COLUMNS[entity]:
        if c not in df.columns:
            df[c] = ""
    return df[ENTITY_COLUMNS[entity]]


# --------------------------------------------------------------------------- #
# SQLite
# --------------------------------------------------------------------------- #
def save_sqlite(problem: Problem, path: str | Path) -> None:
    """Persist a problem (replacing whatever problem the database held)."""
    frames = problem_to_frames(problem)
    with sqlite3.connect(path) as con:
        for key, df in frames.items():
            df.to_sql(key, con, if_exists="replace", index=False)
        meta = pd.DataFrame(
            [
                {"key": "name", "value": problem.name},
                {"key": "grid", "value": json.dumps({"days": problem.grid.days, "periods": problem.grid.period_labels})},
                {"key": "weights", "value": json.dumps(problem.weights)},
            ]
        )
        meta.to_sql("meta", con, if_exists="replace", index=False)


def load_sqlite(path: str | Path) -> Problem:
    with sqlite3.connect(path) as con:
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        frames = {key: pd.read_sql(f"SELECT * FROM {key}", con) for key in ENTITY_COLUMNS}
    g = json.loads(meta["grid"])
    grid = TimeGrid(days=g["days"], period_labels=g["periods"])
    return problem_from_frames(frames, grid, meta.get("name", "Custom"), json.loads(meta["weights"]))


def save_timetable_sqlite(path: str | Path, label: str, problem: Problem, tt: Timetable) -> None:
    """Store a generated timetable (one row per session) under `label`."""
    rows = [
        {"label": label, "session_id": sid, "day": p.day, "period": p.period, "room_id": p.room_id}
        for sid, p in tt.items()
    ]
    with sqlite3.connect(path) as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS timetables "
            "(label TEXT, session_id TEXT, day INTEGER, period INTEGER, room_id TEXT)"
        )
        con.execute("DELETE FROM timetables WHERE label = ?", (label,))
        con.executemany(
            "INSERT INTO timetables VALUES (:label, :session_id, :day, :period, :room_id)", rows
        )


def load_timetable_sqlite(path: str | Path, label: str) -> Timetable:
    with sqlite3.connect(path) as con:
        rows = con.execute(
            "SELECT session_id, day, period, room_id FROM timetables WHERE label = ?", (label,)
        ).fetchall()
    return {sid: Placement(int(d), int(p), r) for sid, d, p, r in rows}


# --------------------------------------------------------------------------- #
# Publishing: the timetable students see (read-only Student View)
# --------------------------------------------------------------------------- #
def publish_timetable(path: str | Path, problem: Problem, tt: Timetable, label: str) -> dict:
    """Write the dataset + one timetable to a JSON file that the Student View reads.

    The file is self-contained, so students see exactly what the admin published even if the
    admin keeps editing data or generating new timetables afterwards.
    """
    from datetime import datetime

    meta = {"label": label, "published_at": datetime.now().isoformat(timespec="minutes")}
    data = {**meta, "problem": problem_to_dict(problem),
            "timetable": {sid: [p.day, p.period, p.room_id] for sid, p in tt.items()}}
    Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")
    return meta


def load_published(path: str | Path) -> tuple[Problem, Timetable, dict] | None:
    """(problem, timetable, meta) from `publish_timetable`, or None if nothing is published."""
    p = Path(path)
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    problem = problem_from_dict(data["problem"])
    tt = {sid: Placement(int(d), int(per), room) for sid, (d, per, room) in data["timetable"].items()}
    return problem, tt, {"label": data.get("label", ""), "published_at": data.get("published_at", "")}

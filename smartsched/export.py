"""
Timetable views and export (CSV, Excel, PDF).

A *view* is the weekly grid of one entity: a section, a teacher or a room.
`grid_cells` / `build_grid` produce it; the UI and the exporters both use them.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pandas as pd

from .models import Problem, Timetable

VIEWS = ("section", "teacher", "room")

# Muted, readable palette (works on light and dark backgrounds).
PALETTE = [
    "#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#76B7B2", "#EDC948", "#B07AA1",
    "#FF9DA7", "#9C755F", "#86BCB6", "#D37295", "#A0CBE8", "#FFBE7D", "#8CD17D",
]


def course_color(code: str) -> str:
    """Stable colour per course code (lab and lecture of a subject share a colour)."""
    base = code.rstrip("L")
    h = int(hashlib.md5(base.encode()).hexdigest(), 16)
    return PALETTE[h % len(PALETTE)]


def entities(problem: Problem, view: str) -> list[tuple[str, str]]:
    """[(id, display name)] of all sections / teachers / rooms."""
    src = {"section": problem.sections, "teacher": problem.teachers, "room": problem.rooms}[view]
    return [(k, v.name) for k, v in src.items()]


def _matches(problem: Problem, tt: Timetable, sid: str, view: str, entity_id: str) -> bool:
    s = problem.session_by_id[sid]
    return {"section": s.section_id, "teacher": s.teacher_id, "room": tt[sid].room_id}[view] == entity_id


def grid_cells(problem: Problem, tt: Timetable, view: str, entity_id: str) -> dict[tuple[int, int], list[str]]:
    """(day, period) -> session ids occupying that cell, for one entity."""
    cells: dict[tuple[int, int], list[str]] = {}
    for sid, p in tt.items():
        if _matches(problem, tt, sid, view, entity_id):
            for sl in p.occupied(problem.session_by_id[sid].duration):
                cells.setdefault((sl.day, sl.period), []).append(sid)
    return cells


def cell_text(problem: Problem, tt: Timetable, sid: str, view: str, sep: str = "\n") -> str:
    """Short text for a grid cell: course + the two dimensions not fixed by the view."""
    s = problem.session_by_id[sid]
    c = problem.courses[s.course_id]
    parts = [f"{c.code} {c.title}"]
    if view != "room":
        parts.append(problem.rooms[tt[sid].room_id].name)
    if view != "teacher":
        parts.append(problem.teachers[s.teacher_id].name)
    if view != "section":
        parts.append(problem.sections[s.section_id].name)
    return sep.join(parts)


def build_grid(problem: Problem, tt: Timetable, view: str, entity_id: str) -> pd.DataFrame:
    g = problem.grid
    cells = grid_cells(problem, tt, view, entity_id)
    data = {
        day: [" | ".join(cell_text(problem, tt, sid, view, " / ") for sid in cells.get((d, p), []))
              for p in range(g.n_periods)]
        for d, day in enumerate(g.days)
    }
    index = [f"P{p + 1} {lab}" for p, lab in enumerate(g.period_labels)]
    return pd.DataFrame(data, index=index)


def flat_table(problem: Problem, tt: Timetable) -> pd.DataFrame:
    g = problem.grid
    rows = []
    for sid, p in sorted(tt.items(), key=lambda kv: (kv[1].day, kv[1].period, kv[0])):
        s = problem.session_by_id[sid]
        c = problem.courses[s.course_id]
        last = p.period + s.duration - 1
        rows.append({
            "session_id": sid,
            "course_code": c.code,
            "course_title": c.title,
            "type": s.type,
            "session": f"{s.index}/{s.of}",
            "section": problem.sections[s.section_id].name,
            "teacher": problem.teachers[s.teacher_id].name,
            "room": problem.rooms[p.room_id].name,
            "day": g.days[p.day],
            "periods": f"P{p.period + 1}" + (f"-P{last + 1}" if last != p.period else ""),
            "time": f"{g.period_labels[p.period].split('-')[0]}-{g.period_labels[last].split('-')[-1]}",
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def export_csv(problem: Problem, tt: Timetable, path: str | Path | None = None) -> bytes:
    data = flat_table(problem, tt).to_csv(index=False).encode("utf-8")
    if path:
        Path(path).write_bytes(data)
    return data


# --------------------------------------------------------------------------- #
# Excel
# --------------------------------------------------------------------------- #
def _sheet_name(prefix: str, name: str, used: set[str]) -> str:
    base = f"{prefix} {name}".replace("/", "-").replace(":", "")
    for ch in "[]*?\\":
        base = base.replace(ch, "")
    base = base[:31]
    out, k = base, 2
    while out in used:
        out = f"{base[:28]}~{k}"
        k += 1
    used.add(out)
    return out


def export_excel(problem: Problem, tt: Timetable, path: str | Path | None = None,
                 views: tuple[str, ...] = VIEWS) -> bytes:
    """Workbook with an 'All Sessions' sheet and one colour-coded grid sheet per entity."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    g = problem.grid
    wb = Workbook()
    ws = wb.active
    ws.title = "All Sessions"
    flat = flat_table(problem, tt)
    ws.append(list(flat.columns))
    for row in flat.itertuples(index=False):
        ws.append(list(row))
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F2937")
    for i, col in enumerate(flat.columns, start=1):
        ws.column_dimensions[get_column_letter(i)].width = max(10, min(40, int(flat[col].astype(str).str.len().max() or 10) + 2))

    thin = Side(style="thin", color="9CA3AF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    used = {ws.title}
    prefix = {"section": "Sec", "teacher": "Tch", "room": "Room"}
    for view in views:
        for eid, name in entities(problem, view):
            sh = wb.create_sheet(_sheet_name(prefix[view], name, used))
            sh.append([f"{view.title()}: {name}"])
            sh["A1"].font = Font(bold=True, size=13)
            sh.append(["Period"] + g.days)
            for cell in sh[2]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F2937")
                cell.alignment = Alignment(horizontal="center")
            cells = grid_cells(problem, tt, view, eid)
            for per in range(g.n_periods):
                sh.append([f"P{per + 1}\n{g.period_labels[per]}"] +
                          ["\n".join(cell_text(problem, tt, sid, view) for sid in cells.get((d, per), []))
                           for d in range(g.n_days)])
                r = per + 3
                sh.row_dimensions[r].height = 62
                for d in range(g.n_days + 1):
                    c = sh.cell(row=r, column=d + 1)
                    c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
                    c.border = border
                    sids = cells.get((d - 1, per)) if d else None
                    if sids:
                        code = problem.courses[problem.session_by_id[sids[0]].course_id].code
                        c.fill = PatternFill("solid", fgColor=course_color(code).lstrip("#"))
            sh.column_dimensions["A"].width = 14
            for d in range(g.n_days):
                sh.column_dimensions[get_column_letter(d + 2)].width = 30

    buf = io.BytesIO()
    wb.save(buf)
    data = buf.getvalue()
    if path:
        Path(path).write_bytes(data)
    return data


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #
def export_pdf(problem: Problem, tt: Timetable, path: str | Path | None = None,
               views: tuple[str, ...] = ("section",), title: str = "SmartSched AI Timetable",
               only: str | None = None) -> bytes:
    """One landscape page per entity with a colour-coded weekly grid (`only`: a single entity id)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    g = problem.grid
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=1.2 * cm, rightMargin=1.2 * cm,
                            topMargin=1.2 * cm, bottomMargin=1.2 * cm, title=title)
    styles = getSampleStyleSheet()
    cell_style = ParagraphStyle("cell", parent=styles["BodyText"], fontSize=7.5, leading=9, alignment=1)
    head_style = ParagraphStyle("head", parent=styles["BodyText"], fontSize=8.5, leading=10, alignment=1,
                                textColor=colors.white, fontName="Helvetica-Bold")
    story = []
    first = True
    for view in views:
        for eid, name in entities(problem, view):
            if only is not None and eid != only:
                continue
            if not first:
                story.append(PageBreak())
            first = False
            story.append(Paragraph(f"{title} &mdash; {view.title()}: <b>{name}</b>", styles["Title"]))
            story.append(Paragraph(problem.name, styles["Normal"]))
            story.append(Spacer(1, 0.3 * cm))
            cells = grid_cells(problem, tt, view, eid)
            data = [[Paragraph("Period", head_style)] + [Paragraph(d, head_style) for d in g.days]]
            style = [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F2937")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9CA3AF")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BACKGROUND", (0, 1), (0, -1), colors.HexColor("#E5E7EB")),
            ]
            for per in range(g.n_periods):
                row = [Paragraph(f"<b>P{per + 1}</b><br/>{g.period_labels[per]}", cell_style)]
                for d in range(g.n_days):
                    sids = cells.get((d, per), [])
                    row.append(Paragraph("<br/>".join(cell_text(problem, tt, sid, view, "<br/>") for sid in sids), cell_style))
                    if sids:
                        code = problem.courses[problem.session_by_id[sids[0]].course_id].code
                        style.append(("BACKGROUND", (d + 1, per + 1), (d + 1, per + 1), colors.HexColor(course_color(code))))
                data.append(row)
            col_w = (doc.width - 2.6 * cm) / g.n_days
            table = Table(data, colWidths=[2.6 * cm] + [col_w] * g.n_days, rowHeights=[0.8 * cm] + [2.3 * cm] * g.n_periods)
            table.setStyle(TableStyle(style))
            story.append(table)
    doc.build(story)
    data = buf.getvalue()
    if path:
        Path(path).write_bytes(data)
    return data

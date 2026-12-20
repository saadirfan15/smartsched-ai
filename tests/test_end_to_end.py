"""Load data -> solve -> optimize -> explain -> export (files exist), plus storage round-trips."""
from smartsched.constraints import check_hard
from smartsched.csp.solver import SolverConfig, solve
from smartsched.explain import explain_session
from smartsched.export import build_grid, export_csv, export_excel, export_pdf
from smartsched.loader import (
    load_json, load_sqlite, load_timetable_sqlite, problem_from_frames, problem_to_frames, save_json, save_sqlite,
    save_timetable_sqlite,
)
from smartsched.optimize import GAConfig, SAConfig, genetic_algorithm, simulated_annealing

from .conftest import DATA


def test_full_pipeline(tmp_path):
    pb = load_json(DATA / "sample_medium.json")
    csp = solve(pb, SolverConfig())
    assert csp.solved
    ga = genetic_algorithm(pb, csp.timetable, GAConfig(population_size=12, generations=15, csp_seeds=1))
    sa = simulated_annealing(pb, csp.timetable, SAConfig(iterations=500))
    best = min((ga, sa), key=lambda r: r.final_penalty)
    tt = best.timetable
    assert check_hard(pb, tt) == []
    assert best.final_penalty <= best.initial_penalty

    # Explanation for every scheduled session
    for sid in list(tt)[:10]:
        ex = explain_session(pb, tt, sid, csp)
        assert ex.hard and ex.search
        assert "MRV" in ex.as_markdown()

    # Views per section / teacher / room
    for view, ids in (("section", pb.sections), ("teacher", pb.teachers), ("room", pb.rooms)):
        grid = build_grid(pb, tt, view, next(iter(ids)))
        assert grid.shape == (pb.grid.n_periods, pb.grid.n_days)

    paths = {"csv": tmp_path / "tt.csv", "xlsx": tmp_path / "tt.xlsx", "pdf": tmp_path / "tt.pdf"}
    export_csv(pb, tt, paths["csv"])
    export_excel(pb, tt, paths["xlsx"])
    export_pdf(pb, tt, paths["pdf"], views=("section", "teacher", "room"))
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 500
    assert paths["pdf"].read_bytes()[:4] == b"%PDF"
    assert len(paths["csv"].read_text().splitlines()) == len(pb.sessions) + 1

    from openpyxl import load_workbook
    wb = load_workbook(paths["xlsx"])
    assert "All Sessions" in wb.sheetnames
    assert len(wb.sheetnames) == 1 + len(pb.sections) + len(pb.teachers) + len(pb.rooms)

    # SQLite: timetable round-trip
    db = tmp_path / "smartsched.db"
    save_sqlite(pb, db)
    save_timetable_sqlite(db, "best", pb, tt)
    assert load_timetable_sqlite(db, "best") == tt


def test_storage_round_trips(tmp_path, samples):
    pb = samples["small"]
    save_json(pb, tmp_path / "p.json")
    save_sqlite(pb, tmp_path / "p.db")
    for loaded in (load_json(tmp_path / "p.json"), load_sqlite(tmp_path / "p.db"),
                   problem_from_frames(problem_to_frames(pb), pb.grid, pb.name, pb.weights)):
        assert loaded.summary() == pb.summary()
        assert [s.id for s in loaded.sessions] == [s.id for s in pb.sessions]
        t = next(iter(pb.teachers))
        assert loaded.teachers[t].unavailable_slots == pb.teachers[t].unavailable_slots
        assert loaded.teachers[t].preferred_slots == pb.teachers[t].preferred_slots
        assert loaded.weights == pb.weights

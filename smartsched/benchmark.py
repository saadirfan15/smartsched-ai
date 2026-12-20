"""
Benchmark: compare CSP variants (with / without heuristics) and the optimizers.

    python -m smartsched.benchmark            # all datasets, writes results/
    python -m smartsched.benchmark --quick    # fewer generations/iterations

Metrics per run: time, nodes expanded, backtracks, domain reductions, final
soft penalty and hard violations (which must always be 0 for a solved run).
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from .constraints import check_hard, soft_penalty
from .csp.solver import SolverConfig, solve
from .csp.variables import CSPModel
from .models import Problem
from .optimize.annealing import SAConfig, simulated_annealing
from .optimize.genetic import GAConfig, genetic_algorithm

CSP_VARIANTS: list[tuple[str, dict]] = [
    ("Plain backtracking", dict(use_mrv=False, use_degree=False, use_lcv=False, forward_checking=False,
                                ac3_preprocess=False)),
    ("MRV + Degree", dict(use_lcv=False, forward_checking=False, ac3_preprocess=False)),
    ("MRV + Degree + FC", dict(use_lcv=False, ac3_preprocess=False)),
    ("MRV + Degree + LCV + FC", dict(ac3_preprocess=False)),
    ("MRV + Degree + LCV + FC + AC-3", dict()),
    ("Full + MAC", dict(mac=True)),
]
REFERENCE_VARIANT = "MRV + Degree + FC"  # fast solver that seeds GA / SA in the benchmark


@dataclass
class BenchmarkResult:
    table: pd.DataFrame
    ga_history: dict[str, pd.DataFrame] = field(default_factory=dict)
    sa_history: dict[str, pd.DataFrame] = field(default_factory=dict)


def run_benchmark(
    problems: dict[str, Problem],
    csp_time_limit: float = 20.0,
    ga_config: GAConfig | None = None,
    sa_config: SAConfig | None = None,
    variants: list[str] | None = None,
    run_optimizers: bool = True,
    progress: Callable[[str], None] | None = None,
) -> BenchmarkResult:
    rows = []
    out = BenchmarkResult(pd.DataFrame())
    for ds_name, pb in problems.items():
        model = CSPModel(pb)
        seed_tt = None
        for name, kw in CSP_VARIANTS:
            if variants and name not in variants:
                continue
            if progress:
                progress(f"{ds_name}: {name}")
            res = solve(pb, SolverConfig(time_limit=csp_time_limit, **kw))
            st = res.stats
            rows.append({
                "dataset": ds_name, "algorithm": name, "stage": "CSP", "status": st.status,
                "time_s": round(st.time_s, 3), "nodes": st.nodes_expanded, "backtracks": st.backtracks,
                "domain_reductions": st.domain_reductions,
                "soft_penalty": round(soft_penalty(pb, res.timetable).total, 2) if res.solved else None,
                "hard_violations": len(check_hard(pb, res.timetable)) if res.solved else None,
            })
            if res.solved and (name == REFERENCE_VARIANT or seed_tt is None):
                seed_tt = res.timetable
        if not run_optimizers or seed_tt is None:
            continue
        base_pen = soft_penalty(pb, seed_tt).total
        for label, runner in (
            ("Genetic Algorithm", lambda: genetic_algorithm(pb, seed_tt, ga_config, model=model)),
            ("Simulated Annealing", lambda: simulated_annealing(pb, seed_tt, sa_config, model=model)),
        ):
            if progress:
                progress(f"{ds_name}: {label}")
            r = runner()
            rows.append({
                "dataset": ds_name, "algorithm": label, "stage": "Optimizer", "status": "done",
                "time_s": round(r.time_s, 3), "nodes": r.evaluations, "backtracks": None, "domain_reductions": None,
                "soft_penalty": round(r.final_penalty, 2),
                "hard_violations": len(check_hard(pb, r.timetable)),
                "start_penalty": round(base_pen, 2),
                "improvement_pct": round(r.improvement_pct, 1),
            })
            hist = pd.DataFrame(r.history)
            (out.ga_history if label.startswith("Genetic") else out.sa_history)[ds_name] = hist
    out.table = pd.DataFrame(rows)
    return out


def save_charts(result: BenchmarkResult, folder: str | Path) -> list[Path]:
    """Matplotlib PNGs used by the README."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for ds, h in result.ga_history.items():
        ax.plot(h["generation"], h["best_penalty"], label=f"{ds} best")
        ax.plot(h["generation"], h["avg_penalty"], "--", alpha=0.6, label=f"{ds} average")
    ax.set(title="Genetic Algorithm convergence", xlabel="Generation", ylabel="Soft penalty")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    paths.append(folder / "ga_convergence.png")
    fig.tight_layout()
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for ds, h in result.sa_history.items():
        ax.plot(h["iteration"], h["current_penalty"], alpha=0.5, label=f"{ds} current")
        ax.plot(h["iteration"], h["best_penalty"], label=f"{ds} best")
    ax.set(title="Simulated Annealing penalty", xlabel="Iteration", ylabel="Soft penalty")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    paths.append(folder / "sa_penalty.png")
    fig.tight_layout()
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)

    csp = result.table[result.table["stage"] == "CSP"]
    if not csp.empty:
        pivot = csp.pivot(index="algorithm", columns="dataset", values="time_s")
        pivot = pivot.reindex([n for n, _ in CSP_VARIANTS if n in pivot.index])
        fig, ax = plt.subplots(figsize=(9, 4.8))
        pivot.plot.barh(ax=ax)
        ax.set(title="CSP solve time by heuristic configuration (timeouts shown at the limit)",
               xlabel="Seconds", ylabel="")
        ax.grid(alpha=0.3, axis="x")
        paths.append(folder / "csp_heuristics.png")
        fig.tight_layout()
        fig.savefig(paths[-1], dpi=120)
        plt.close(fig)
    return paths


def main() -> None:
    from .loader import load_json

    ap = argparse.ArgumentParser(description="SmartSched AI benchmark")
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent.parent / "data"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results"))
    ap.add_argument("--time-limit", type=float, default=20.0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    problems = {size: load_json(Path(args.data) / f"sample_{size}.json") for size in ("small", "medium", "large")}
    ga = GAConfig(generations=40) if args.quick else GAConfig()
    sa = SAConfig(iterations=1500) if args.quick else SAConfig()
    t0 = time.perf_counter()
    res = run_benchmark(problems, args.time_limit, ga, sa, progress=lambda m: print("  running", m, flush=True))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.table.to_csv(out / "benchmark.csv", index=False)
    for p in save_charts(res, out):
        print("chart:", p)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res.table)
    print(f"done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

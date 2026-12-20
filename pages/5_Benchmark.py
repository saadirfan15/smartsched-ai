"""Benchmark: CSP with/without heuristics, GA and SA on the sample datasets."""
import pandas as pd
import streamlit as st

from smartsched.benchmark import CSP_VARIANTS, REFERENCE_VARIANT, run_benchmark
from smartsched.charts import csp_bars, ga_convergence, sa_curve
from smartsched.loader import load_json
from smartsched.optimize import GAConfig, SAConfig
from smartsched.ui import DATA_DIR, ROOT, setup_page

setup_page("Benchmark", "📊")
st.title("📊 Benchmark")
st.caption("Runs every algorithm on the sample datasets. Every solved timetable must have **0 hard violations**.")

with st.container(border=True):
    c1, c2 = st.columns([1, 2])
    datasets = c1.multiselect("Datasets", ["small", "medium", "large"], default=["small", "medium", "large"])
    variant_names = [n for n, _ in CSP_VARIANTS]
    variants = c2.multiselect("CSP variants", variant_names, default=variant_names)
    c3, c4, c5, c6 = st.columns(4)
    time_limit = c3.number_input("CSP time limit (s)", 1.0, 300.0, 15.0, step=5.0,
                                 help="Plain backtracking times out on the large dataset.")
    run_opt = c4.toggle("Run GA and SA", True)
    gens = c5.number_input("GA generations", 5, 1000, 80, step=10, disabled=not run_opt)
    iters = c6.number_input("SA iterations", 100, 50_000, 3000, step=500, disabled=not run_opt)
    st.caption(f"GA and SA start from the **{REFERENCE_VARIANT}** solution of each dataset.")
    start = st.button("▶ Run benchmark", type="primary", disabled=not datasets)

if start:
    problems = {d: load_json(DATA_DIR / f"sample_{d}.json") for d in datasets}
    status = st.status("Running benchmark…", expanded=True)
    with status:
        res = run_benchmark(problems, time_limit, GAConfig(generations=int(gens)), SAConfig(iterations=int(iters)),
                            variants=variants or None, run_optimizers=run_opt, progress=lambda m: st.write(f"⏳ {m}"))
    status.update(label="Benchmark finished", state="complete", expanded=False)
    st.session_state.benchmark = res

res = st.session_state.benchmark
if res is None:
    saved = ROOT / "results" / "benchmark.csv"
    if saved.exists():
        st.info("Showing the last results saved by `python -m smartsched.benchmark`. Press **Run benchmark** to refresh.")
        st.dataframe(pd.read_csv(saved), hide_index=True, width="stretch")
    else:
        st.info("Press **Run benchmark** to start.")
    st.stop()

table = res.table
st.markdown("### Results")
solved = table[table["hard_violations"].notna()]
if (solved["hard_violations"] == 0).all():
    st.success(f"All {len(solved)} completed runs have 0 hard violations.")
else:
    st.error("Some runs produced hard violations!")


def _status_style(v):
    return "color:#ff8a8a;font-weight:700" if v in ("timeout", "node_limit", "no_solution") else ""


st.dataframe(
    table.style.map(_status_style, subset=["status"]).format(precision=3, na_rep="-"),
    hide_index=True, width="stretch",
    column_config={"time_s": "time (s)", "nodes": st.column_config.NumberColumn("nodes / evaluations"),
                   "soft_penalty": "soft penalty", "hard_violations": "hard violations",
                   "improvement_pct": "improvement %", "start_penalty": "start penalty"},
)
st.download_button("⬇️ Download CSV", table.to_csv(index=False), "benchmark.csv", "text/csv")

st.markdown("### CSP: with vs without heuristics")
order = [n for n, _ in CSP_VARIANTS]
metric = st.radio("Metric", ["time_s", "nodes", "backtracks"], horizontal=True,
                  format_func={"time_s": "Time", "nodes": "Nodes expanded", "backtracks": "Backtracks"}.get)
st.plotly_chart(csp_bars(table, metric, order, log=st.toggle("Log scale", metric != "time_s")))
st.caption("Plain backtracking assigns sessions in input order. The visiting teachers' sessions (only a few "
           "free mornings) come last, so their slots are already taken and the search thrashes. MRV schedules "
           "these sessions first, and forward checking spots the dead end immediately.")

if res.ga_history or res.sa_history:
    st.markdown("### Optimizers")
    c1, c2 = st.columns(2)
    if res.ga_history:
        c1.plotly_chart(ga_convergence(res.ga_history))
    if res.sa_history:
        c2.plotly_chart(sa_curve(res.sa_history))
    opt = table[table["stage"] == "Optimizer"][["dataset", "algorithm", "start_penalty", "soft_penalty",
                                                "improvement_pct", "time_s", "hard_violations"]]
    st.dataframe(opt, hide_index=True, width="stretch")

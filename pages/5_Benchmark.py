"""Benchmark: CSP with/without heuristics, GA and SA on the sample datasets."""
import pandas as pd
import streamlit as st

from smartsched.benchmark import CSP_VARIANTS, REFERENCE_VARIANT, run_benchmark
from smartsched.charts import csp_bars, ga_convergence, sa_curve
from smartsched.loader import load_json
from smartsched.optimize import GAConfig, SAConfig
from smartsched.ui import DATA_DIR, ROOT, page_header, setup_page

setup_page("Benchmark", "📊")
page_header("Benchmark", "How much each heuristic speeds up the search, and how GA and SA compare on the same start.")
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
    start = st.button("Run benchmark", type="primary", disabled=not datasets, icon=":material/play_arrow:")

if start:
    problems = {d: load_json(DATA_DIR / f"sample_{d}.json") for d in datasets}
    status = st.status("Running benchmark…", expanded=True)
    with status:
        res = run_benchmark(problems, time_limit, GAConfig(generations=int(gens)), SAConfig(iterations=int(iters)),
                            variants=variants or None, run_optimizers=run_opt, progress=lambda m: st.write(m))
    status.update(label="Benchmark finished", state="complete", expanded=False)
    st.session_state.benchmark = res

res = st.session_state.benchmark
saved = ROOT / "results" / "benchmark.csv"
if res is not None:
    table = res.table
elif saved.exists():
    table = pd.read_csv(saved)
    st.info("Showing the last results saved by `python -m smartsched.benchmark`. Press Run benchmark to refresh.")
else:
    st.info("Press Run benchmark to compare the algorithms.")
    st.stop()

# ---- Key findings on the largest dataset in the table ----
csp = table[table["stage"] == "CSP"]
if not csp.empty:
    ds = max(csp["dataset"].unique(), key=lambda d: csp[csp["dataset"] == d]["nodes"].max())
    sub = csp[csp["dataset"] == ds].set_index("algorithm")
    st.markdown(f"### Key findings on the {ds} dataset")
    k = st.columns(4)
    if "Plain backtracking" in sub.index:
        plain = sub.loc["Plain backtracking"]
        timed_out = plain["status"] in ("timeout", "node_limit")
        k[0].metric("Plain backtracking", "Timed out" if timed_out else f"{plain['time_s']:.2f} s",
                    f"{int(plain['backtracks']):,} backtracks", delta_color="off", delta_arrow="off")
    solved_v = sub[sub["status"] == "solved"]
    if not solved_v.empty:
        best = solved_v["time_s"].idxmin()
        k[1].metric("Fastest search", f"{solved_v.loc[best, 'time_s']:.2f} s", best, delta_color="off", delta_arrow="off")
        if "Plain backtracking" in sub.index:
            k[2].metric("Speed-up vs plain", f"{sub.loc['Plain backtracking', 'time_s'] / max(solved_v.loc[best, 'time_s'], 1e-3):.0f}x"
                        + ("+" if timed_out else ""), "plain run was cut off" if timed_out else None, delta_color="off", delta_arrow="off")
    opt_rows = table[(table["stage"] == "Optimizer") & (table["dataset"] == ds)]
    if not opt_rows.empty:
        top = opt_rows.loc[opt_rows["improvement_pct"].idxmax()]
        k[3].metric("Penalty cut by best optimizer", f"{top['improvement_pct']:.0f}%", top["algorithm"], delta_color="off", delta_arrow="off")

st.markdown("### Results")
solved = table[table["hard_violations"].notna()]
if (solved["hard_violations"] == 0).all():
    st.success(f"All {len(solved)} completed runs have 0 hard violations.")
else:
    st.error("Some runs produced hard violations.")


def _status_style(v):
    return "color:#C2413B;font-weight:700" if v in ("timeout", "node_limit", "no_solution") else ""


for col in ("nodes", "backtracks", "domain_reductions", "hard_violations"):
    if col in table:
        table[col] = table[col].astype("Int64")
st.dataframe(
    table.style.map(_status_style, subset=["status"]).format(precision=3, na_rep="-"),
    hide_index=True, width="stretch",
    column_config={"time_s": "time (s)", "nodes": st.column_config.NumberColumn("nodes / evaluations"),
                   "soft_penalty": "soft penalty", "hard_violations": "hard violations",
                   "improvement_pct": "improvement %", "start_penalty": "start penalty"},
)
st.download_button("Download CSV", table.to_csv(index=False), "benchmark.csv", "text/csv", icon=":material/download:")

st.markdown("### CSP: with vs without heuristics")
order = [n for n, _ in CSP_VARIANTS]
metric = st.radio("Metric", ["time_s", "nodes", "backtracks"], horizontal=True,
                  format_func={"time_s": "Time", "nodes": "Nodes expanded", "backtracks": "Backtracks"}.get)
st.plotly_chart(csp_bars(table, metric, order, log=st.toggle("Log scale", metric != "time_s")))
st.caption("Plain backtracking assigns sessions in input order. The visiting teachers' sessions (only a few "
           "free mornings) come last, so their slots are already taken and the search thrashes. MRV schedules "
           "these sessions first, and forward checking spots the dead end immediately.")

st.markdown("### Optimizers")
if res is not None and (res.ga_history or res.sa_history):
    c1, c2 = st.columns(2)
    if res.ga_history:
        c1.plotly_chart(ga_convergence(res.ga_history))
    if res.sa_history:
        c2.plotly_chart(sa_curve(res.sa_history))
else:
    imgs = [ROOT / "results" / f for f in ("ga_convergence.png", "sa_penalty.png")]
    imgs = [i for i in imgs if i.exists()]
    if imgs:
        for col, img in zip(st.columns(len(imgs)), imgs):
            col.image(str(img))
opt = table[table["stage"] == "Optimizer"][["dataset", "algorithm", "start_penalty", "soft_penalty",
                                            "improvement_pct", "time_s", "hard_violations"]]
if not opt.empty:
    st.dataframe(opt, hide_index=True, width="stretch")

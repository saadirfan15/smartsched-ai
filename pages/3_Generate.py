"""Generate: configure CSP heuristics and optimizers, run the two-stage pipeline."""
import pandas as pd
import streamlit as st

from smartsched.charts import ga_convergence, sa_curve, sa_temperature
from smartsched.constraints import check_hard, soft_penalty
from smartsched.csp.solver import BacktrackingSolver, SolverConfig
from smartsched.csp.variables import CSPModel
from smartsched.optimize import GAConfig, SAConfig, genetic_algorithm, simulated_annealing
from smartsched.export import entities
from smartsched.ui import board, page_header, setup_page, soft_table

problem = setup_page("Generate", "⚡")
page_header("Generate", "Find a clash-free week with CSP search, then improve it with a Genetic Algorithm or Simulated Annealing.")
st.caption(f"Dataset: **{st.session_state.dataset_label}**: {len(problem.sessions)} sessions to place in "
           f"{problem.grid.n_slots} slots × {len(problem.rooms)} rooms.")

left, right = st.columns(2)
with left.container(border=True):
    st.markdown("#### Stage 1: CSP solver")
    c1, c2 = st.columns(2)
    use_mrv = c1.toggle("MRV (min remaining values)", True, help="Pick the session with the fewest legal values left.")
    use_degree = c1.toggle("Degree heuristic", True, help="Tie-break: the most constraints on unassigned sessions.")
    use_lcv = c1.toggle("LCV (least constraining value)", True,
                        help="Try first the (slot, room) that removes the fewest options from neighbours.")
    fc = c2.toggle("Forward checking", True, help="After each assignment, prune neighbours' domains.")
    ac3_pre = c2.toggle("AC-3 preprocessing", True, help="Make every arc consistent once before search.")
    mac = c2.toggle("MAC (AC-3 during search)", False, help="Maintain arc consistency after every assignment.")
    c3, c4 = st.columns(2)
    time_limit = c3.number_input("Time limit (s)", 1.0, 600.0, 30.0, step=5.0)
    shuffle = c4.number_input("Random seed (0 = deterministic)", 0, 10_000, 0,
                              help="Shuffles value order and breaks ties randomly, producing a different valid timetable.")

with right.container(border=True):
    st.markdown("#### Stage 2: Optimizer")
    algo = st.radio("Algorithm", ["Genetic Algorithm", "Simulated Annealing", "Both (compare)", "None (CSP only)"],
                    index=2, horizontal=True)
    tab_ga, tab_sa = st.tabs(["GA parameters", "SA parameters"])
    with tab_ga:
        g1, g2, g3 = st.columns(3)
        pop = g1.number_input("Population size", 4, 200, 30, step=2)
        gens = g2.number_input("Generations", 1, 2000, 120, step=10)
        cx_type = g3.selectbox("Crossover", ["uniform", "day"], help="Day-based: genes on a random subset of days "
                                                                    "come from parent A, the rest from parent B.")
        g4, g5, g6 = st.columns(3)
        cx_rate = g4.slider("Crossover rate", 0.0, 1.0, 0.85, 0.05)
        mut_rate = g5.slider("Mutation rate", 0.0, 1.0, 0.4, 0.05)
        csp_seeds = g6.number_input("CSP re-runs for seeding", 0, 10, 3)
        st.caption("Tournament selection k = 3 · elitism keeps the top 2 · children are repaired after crossover.")
    with tab_sa:
        s1, s2, s3 = st.columns(3)
        t0 = s1.number_input("T0 (initial temperature)", 0.01, 1000.0, 5.0)
        alpha = s2.number_input("α (cooling factor)", 0.5, 0.99999, 0.998, step=0.001, format="%.4f")
        iters = s3.number_input("Iterations", 10, 100_000, 4000, step=500)
        st.caption(f"Final temperature ≈ {t0 * alpha ** iters:.4g}")

clicked = st.button("Generate timetable", type="primary", width="stretch", icon=":material/bolt:")

if clicked:
    cfg = SolverConfig(use_mrv=use_mrv, use_degree=use_degree, use_lcv=use_lcv, forward_checking=fc,
                       ac3_preprocess=ac3_pre, mac=mac, time_limit=float(time_limit),
                       shuffle_seed=int(shuffle) if shuffle else None)
    bar = st.progress(0.0, "Building CSP model…")
    model = CSPModel(problem)

    def csp_progress(done, total, stats):
        bar.progress(min(0.3, 0.3 * done / total), f"CSP search: {done}/{total} sessions placed, "
                                                   f"{stats.backtracks} backtracks")

    result = BacktrackingSolver(problem, cfg, csp_progress, model).solve()
    st.session_state.csp_result = result
    st.session_state.opt_results = {}
    st.session_state.final_tt = None
    if result.solved:
        st.session_state.final_tt = result.timetable
        st.session_state.final_label = "CSP"
        run_ga = algo in ("Genetic Algorithm", "Both (compare)")
        run_sa = algo in ("Simulated Annealing", "Both (compare)")
        if run_ga:
            span = 0.35 if run_sa else 0.7
            ga_cfg = GAConfig(population_size=int(pop), generations=int(gens), crossover_rate=cx_rate,
                              mutation_rate=mut_rate, crossover=cx_type, csp_seeds=int(csp_seeds))
            bar.progress(0.3, "GA: building initial population…")
            st.session_state.opt_results["Genetic Algorithm"] = genetic_algorithm(
                problem, result.timetable, ga_cfg, model=model,
                progress=lambda g_, n, best: bar.progress(0.3 + span * g_ / n, f"GA generation {g_}/{n}: best penalty {best:g}"))
        if run_sa:
            base = 0.65 if run_ga else 0.3
            sa_cfg = SAConfig(t0=float(t0), alpha=float(alpha), iterations=int(iters))
            st.session_state.opt_results["Simulated Annealing"] = simulated_annealing(
                problem, result.timetable, sa_cfg, model=model,
                progress=lambda k, n, best: bar.progress(base + (1 - base) * k / n, f"SA iteration {k}/{n}: best penalty {best:g}"))
        if st.session_state.opt_results:
            best_name, best = min(st.session_state.opt_results.items(), key=lambda kv: kv[1].final_penalty)
            st.session_state.final_tt = best.timetable
            st.session_state.final_label = best_name
    bar.progress(1.0, "Done")
    st.rerun()

# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
result = st.session_state.csp_result
if result is None:
    st.info("Choose the options above, then press Generate timetable.")
    st.stop()

st.markdown("### Stage 1 results: CSP")
st.caption(f"Configuration: {result.config.label()}")
s = result.stats
m = st.columns(6)
m[0].metric("Status", s.status.replace("_", " ").title())
m[1].metric("Time", f"{s.time_s:.2f} s")
m[2].metric("Nodes expanded", f"{s.nodes_expanded:,}")
m[3].metric("Backtracks", f"{s.backtracks:,}")
m[4].metric("Domain reductions", f"{s.domain_reductions:,}")
m[5].metric("AC-3 revisions", f"{s.ac3_revisions:,}")
with st.expander("All statistics"):
    st.json(s.as_dict())

if not result.solved:
    st.error("No timetable found.")
    for c in result.conflicts:
        st.markdown(f"- {c}")
    st.stop()

hv = check_hard(problem, result.timetable)
csp_pen = soft_penalty(problem, result.timetable).total
st.success(f"Clash-free timetable found: {len(hv)} hard violations, soft penalty {csp_pen:g}.")

opt = st.session_state.opt_results
if opt:
    st.markdown("### Stage 2 results: optimisation")
    cols = st.columns(len(opt))
    for col, (name, r) in zip(cols, opt.items()):
        with col.container(border=True):
            st.markdown(f"**{name}**")
            a, b, c = st.columns(3)
            a.metric("Penalty", f"{r.final_penalty:.1f}", f"{r.final_penalty - r.initial_penalty:+.1f}", delta_color="inverse")
            b.metric("Improved", f"{r.improvement_pct:.0f}%")
            c.metric("Time", f"{r.time_s:.1f} s")
            st.caption(f"{r.evaluations:,} fitness evaluations, hard violations: "
                       f"{len(check_hard(problem, r.timetable))}")
    st.success(f"Final timetable: **{st.session_state.final_label}**, penalty {csp_pen:.1f} → "
               f"{soft_penalty(problem, st.session_state.final_tt).total:.1f}")

    ch1, ch2 = st.columns(2)
    if "Genetic Algorithm" in opt:
        ch1.plotly_chart(ga_convergence({"GA": pd.DataFrame(opt["Genetic Algorithm"].history)}))
    if "Simulated Annealing" in opt:
        h = pd.DataFrame(opt["Simulated Annealing"].history)
        (ch2 if "Genetic Algorithm" in opt else ch1).plotly_chart(sa_curve({"SA": h}))
        with st.expander("SA cooling schedule"):
            st.plotly_chart(sa_temperature(h))

    st.markdown("#### Soft-penalty breakdown")
    tts = {"CSP": result.timetable, **{k: v.timetable for k, v in opt.items()}}
    st.dataframe(soft_table(problem, tts), width="stretch")

st.markdown("### Final timetable")
final_tt = st.session_state.final_tt if st.session_state.final_tt is not None else result.timetable
secs = entities(problem, "section")
sec = st.selectbox("Section", [k for k, _ in secs], format_func=dict(secs).get, key="gen_section")
board(problem, final_tt, "section", sec, reveal=True)
st.page_link("pages/4_Timetable_View.py", label="Open it in Timetable View", icon=":material/calendar_view_week:")

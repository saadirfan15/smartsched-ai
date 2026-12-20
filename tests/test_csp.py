"""Backtracking solver: correctness on all datasets, heuristics, statistics, infeasibility."""
import pytest

from smartsched.constraints import check_hard
from smartsched.csp.heuristics import order_domain_values, select_unassigned_variable
from smartsched.csp.solver import SolverConfig, solve
from smartsched.csp.variables import CSPModel
from smartsched.sample_data import make_impossible


@pytest.mark.parametrize("size", ["small", "medium", "large"])
def test_default_solver_has_zero_hard_violations(samples, size):
    pb = samples[size]
    res = solve(pb, SolverConfig(time_limit=60))
    assert res.solved, res.conflicts
    assert check_hard(pb, res.timetable) == []
    assert len(res.timetable) == len(pb.sessions)
    st = res.stats
    assert st.nodes_expanded >= len(pb.sessions)
    assert st.domain_reductions > 0 and st.time_s > 0


@pytest.mark.parametrize("config", [
    SolverConfig.plain(),
    SolverConfig(use_lcv=False, forward_checking=False, ac3_preprocess=False),
    SolverConfig(use_lcv=False),
    SolverConfig(mac=True),
    SolverConfig(shuffle_seed=3),
], ids=["plain", "mrv-degree", "mrv-fc-ac3", "mac", "shuffled"])
@pytest.mark.parametrize("size", ["small", "medium"])
def test_every_configuration_is_correct(samples, size, config):
    pb = samples[size]
    res = solve(pb, config)
    assert res.solved, res.conflicts
    assert check_hard(pb, res.timetable) == []


def test_impossible_dataset_reports_conflict():
    res = solve(make_impossible(), SolverConfig())
    assert not res.solved
    assert res.stats.status == "no_solution"
    assert any("Teacher Dr. Overbooked has 7 periods of sessions but only 6 available slots" in c
               for c in res.conflicts)


def test_heuristics_beat_plain_backtracking_on_large(samples):
    pb = samples["large"]
    plain = solve(pb, SolverConfig.plain(time_limit=5))
    smart = solve(pb, SolverConfig(use_lcv=False))
    assert smart.solved and smart.stats.backtracks == 0
    assert (not plain.solved) or plain.stats.time_s > 5 * smart.stats.time_s
    assert plain.stats.backtracks > 1000


def test_mrv_picks_smallest_domain_and_degree_breaks_ties(tiny):
    m = CSPModel(tiny)
    domains = {v: set(d) for v, d in m.initial_domains.items()}
    unassigned = set(m.var_ids)
    var, rem = select_unassigned_variable(m, unassigned, lambda v: len(domains[v]), True, True)
    assert rem == min(len(d) for d in domains.values())
    # equalise all domain sizes -> degree decides: A#1/A#2 share T1, S1 and course A
    for v in domains:
        domains[v] = set(sorted(domains[v])[:3])
    var, _ = select_unassigned_variable(m, unassigned, lambda v: len(domains[v]), True, True)
    assert m.degree(var, unassigned) == max(m.degree(v, unassigned) for v in unassigned)


def test_lcv_orders_least_constraining_first(tiny):
    m = CSPModel(tiny)
    domains = {v: set(d) for v, d in m.initial_domains.items()}
    unassigned = set(m.var_ids)
    values, scores = order_domain_values(m, domains, "A#1", unassigned, use_lcv=True)
    assert [scores[v] for v in values] == sorted(scores.values())
    plain, none = order_domain_values(m, domains, "A#1", unassigned, use_lcv=False)
    assert none is None and plain == sorted(plain)


def test_forward_checking_reduces_search_effort(samples):
    pb = samples["medium"]
    no_fc = solve(pb, SolverConfig(use_lcv=False, forward_checking=False, ac3_preprocess=False))
    fc = solve(pb, SolverConfig(use_lcv=False, ac3_preprocess=False))
    assert fc.stats.domain_reductions > 0 and no_fc.stats.domain_reductions == 0
    assert fc.stats.time_s < no_fc.stats.time_s


def test_trace_recorded_for_every_session(samples):
    pb = samples["small"]
    res = solve(pb)
    assert set(res.trace) == {s.id for s in pb.sessions}
    t = next(iter(res.trace.values()))
    assert 1 <= t.remaining_values <= t.initial_domain

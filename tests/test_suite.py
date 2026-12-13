"""Tests for the simulation suite (ctmc_network.experiments.suite)."""
from collections import defaultdict
from dataclasses import replace

import numpy as np
import pytest

from ctmc_network.estimation.data_prep import compute_exposures_and_counts
from ctmc_network.experiments.suite.config import FAMILIES, RunSpec, expand_sweep
from ctmc_network.experiments.suite.execute import run_metrics
from ctmc_network.experiments.suite.generators import build_graph, build_network, null_candidates
from ctmc_network.experiments.suite.run import candidate_stats, run_one
from ctmc_network.simulation.gillespie import simulate_gillespie


@pytest.mark.parametrize("family", FAMILIES)
def test_graph_families_respect_degree_limits_and_are_acyclic(family):
    spec = RunSpec(family=family, n_components=60, max_in=4, max_out=5)
    edges = build_graph(spec, np.random.default_rng(1))
    indeg = defaultdict(int); outdeg = defaultdict(int)
    for p, c in edges:
        indeg[c] += 1; outdeg[p] += 1
        assert p != c
    assert max(indeg.values(), default=0) <= 4 and max(outdeg.values(), default=0) <= 5
    import networkx as nx
    assert nx.is_directed_acyclic_graph(nx.DiGraph(edges))


def test_run_id_is_stable_and_seed_differs_by_rep():
    a, b = RunSpec(rep=0), RunSpec(rep=0)
    assert a.run_id == b.run_id and a.seed == b.seed
    assert RunSpec(rep=1).seed != a.seed


def test_expand_sweep_grid_and_reps():
    specs = expand_sweep({"base": {"n_components": 10}, "grid": {"family": ["chain", "hub"], "T_max": [100, 200]},
                          "reps": 2})
    assert len(specs) == 8 and len({s.run_id for s in specs}) == 8


def test_null_candidates_are_not_true_parents():
    spec = RunSpec(family="sibling", n_components=40, null_edge_frac=0.4)
    rng = np.random.default_rng(spec.seed)
    net, theta, _ = build_network(spec, rng)
    nulls = null_candidates(net, spec, rng)
    for c, cand in nulls.items():
        for j, kind in cand:
            assert j not in net.parents[c] and j != c and kind in ("random", "hard")


def test_candidate_stats_match_package_exposures_without_nulls():
    """With no null candidates, the suite's incremental statistics must equal
    compute_exposures_and_counts (aggregated by state and activation)."""
    spec = RunSpec(family="random_dag", n_components=15, T_max=800.0, null_edge_frac=0.0)
    rng = np.random.default_rng(spec.seed)
    net, _, _ = build_network(spec, rng)
    traj = simulate_gillespie(net, T_max=spec.T_max, seed=7)
    cands = {c: list(net.parents[c]) for c in net.components}
    expo, cnt = candidate_stats(net, traj, cands)
    ref_e, ref_c = compute_exposures_and_counts(net, [traj])
    for c in net.components:
        top = net.components[c].Q.shape[0] - 1
        for (k, a), v in ref_e[c].items():
            if k == top:
                continue
            code = sum(bit << i for i, bit in enumerate(a))
            assert expo[c].get((k, code), 0.0) == pytest.approx(v, rel=1e-9, abs=1e-9)
        for (k, l, a), v in ref_c[c].items():
            if l == k + 1:
                code = sum(bit << i for i, bit in enumerate(a))
                assert cnt[c].get((k, code), 0.0) == v


def test_run_one_reproducible_and_metrics_sane():
    spec = RunSpec(family="hub", n_components=25, T_max=2000.0)
    i1, p1 = run_one(spec)
    i2, p2 = run_one(spec)
    assert i1["events"] == i2["events"]
    assert np.allclose(p1.est.fillna(0), p2.est.fillna(0))
    m = run_metrics(p1)
    assert 0 <= m["share_identified"] <= 1 and set(p1.kind) <= {"true", "random", "hard"}

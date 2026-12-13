"""
Tests for the previous-state-stratified (enriched) coupling estimator.

The scenario used throughout (a 3-state parent that can reach its
trigger state via two different pathways, each carrying a different
true coupling strength) is the same one used in
simulation_studies/run_study_ctbn_ablation.py to empirically demonstrate
that event-triggered coupling is not reducible to a standard CTBN
conditional intensity matrix (see paper's "Continuous-Time Bayesian
Networks" related-work subsection and its cross-referenced empirical
section).
"""
import numpy as np
import pytest

from ctmc_network.core.component import Component
from ctmc_network.core.network import Network
from ctmc_network.simulation.gillespie import simulate_gillespie
from ctmc_network.estimation.data_prep import compute_exposures_and_counts
from ctmc_network.estimation.theta_estimator import estimate_theta_single_parent
from ctmc_network.estimation.enriched_estimator import (
    compute_exposures_and_counts_by_prev_state,
    estimate_theta_by_previous_state,
    compute_exposures_and_counts_by_tgt_at_event,
    estimate_theta_by_tgt_at_event,
)

Q_P = np.array([
    [-0.07, 0.05, 0.02],
    [0.30, -0.45, 0.15],
    [1.00, 0.00, -1.00],
])
Q_C = np.array([[-0.1, 0.1], [1.0, -1.0]])

THETA_CATASTROPHIC = 2.5   # src_prev=0 (Healthy)  -> curr=2 (Failed)
THETA_GRADUAL = 0.3        # src_prev=1 (Degraded) -> curr=2 (Failed)


def _build_network():
    theta5d = np.zeros((3, 3, 2, 2, 2))
    theta5d[0, 2, :, 0, 1] = THETA_CATASTROPHIC
    theta5d[1, 2, :, 0, 1] = THETA_GRADUAL

    net = Network()
    net.add_component(Component("P", Q_P, trigger_states={2}))
    net.add_component(Component("C", Q_C, trigger_states={1}))
    net.add_dependency("P", "C", theta5d)
    return net


def _simulate(n_reps, T_max, seed=0):
    trajectories = []
    for m in range(n_reps):
        net = _build_network()
        trajectories.append(simulate_gillespie(net, T_max=T_max, seed=seed + m))
    return trajectories


def test_missing_edge_raises():
    net = _build_network()
    with pytest.raises(ValueError, match="No edge"):
        compute_exposures_and_counts_by_prev_state(net, [], "C", "P")


def test_stratified_exposures_sum_to_collapsed_exposures():
    """
    Consistency check: summing the src_prev-stratified exposures/counts
    over all strata (including src_prev=None, the pre-first-transition
    window) must recover exactly what the existing, independently-tested
    compute_exposures_and_counts reports for the same (k, activation)
    pair - i.e. stratifying must not lose or double-count exposure.
    """
    net = _build_network()
    trajectories = _simulate(n_reps=5, T_max=2000.0, seed=1)

    exposures_c, counts_c = compute_exposures_and_counts(net, trajectories)
    exposures_e, counts_e = compute_exposures_and_counts_by_prev_state(net, trajectories, "P", "C")

    for k in (0, 1):
        for a in (0, 1):
            collapsed_T = exposures_c["C"].get((k, (a,)), 0.0)
            stratified_T = sum(
                v for (kk, prev, aa), v in exposures_e.items() if kk == k and aa == a
            )
            assert stratified_T == pytest.approx(collapsed_T, rel=1e-9, abs=1e-9)

    for k in (0,):
        for l in (1,):
            for a in (0, 1):
                collapsed_n = counts_c["C"].get((k, l, (a,)), 0)
                stratified_n = sum(
                    v for (kk, ll, prev, aa), v in counts_e.items()
                    if kk == k and ll == l and aa == a
                )
                assert stratified_n == collapsed_n


def test_enriched_estimator_recovers_per_pathway_truth():
    """
    The core recovery check: fitting theta separately within each
    src_prev stratum should land close to that stratum's true value.
    """
    trajectories = _simulate(n_reps=20, T_max=8000.0, seed=11)
    net = _build_network()

    exposures_e, counts_e = compute_exposures_and_counts_by_prev_state(net, trajectories, "P", "C")
    results = estimate_theta_by_previous_state(exposures_e, counts_e, 0, 1, [0, 1])

    theta_catastrophic_hat, se_catastrophic = results[0]
    theta_gradual_hat, se_gradual = results[1]

    assert abs(theta_catastrophic_hat - THETA_CATASTROPHIC) < 4 * se_catastrophic
    assert abs(theta_gradual_hat - THETA_GRADUAL) < 4 * se_gradual
    # The two pathways are genuinely distinguishable, not just noise
    # around a common value.
    assert theta_catastrophic_hat > theta_gradual_hat + 1.0


def test_collapsed_estimate_is_biased_away_from_both_true_values():
    """
    The ablation's central claim in test form: the current-state-only
    (CTBN-equivalent) collapsed estimator, fit on exactly the same data,
    must land measurably away from BOTH true per-pathway values - not
    because of sampling noise (the SE is tiny given the pooled sample
    size), but because it is fitting a single parameter to a mixture of
    two genuinely different regimes.
    """
    trajectories = _simulate(n_reps=20, T_max=8000.0, seed=11)
    net = _build_network()

    exposures_c, counts_c = compute_exposures_and_counts(net, trajectories)
    T_0 = exposures_c["C"].get((0, (0,)), 0.0)
    T_1 = exposures_c["C"].get((0, (1,)), 0.0)
    n_0 = counts_c["C"].get((0, 1, (0,)), 0)
    n_1 = counts_c["C"].get((0, 1, (1,)), 0)
    theta_collapsed, se_collapsed = estimate_theta_single_parent(n_0, T_0, n_1, T_1, 0, 1)

    # Strictly between the two true values (a smeared average)...
    assert THETA_GRADUAL < theta_collapsed < THETA_CATASTROPHIC
    # ...and far outside a handful of standard errors of either one, i.e.
    # this is a real misspecification bias, not a noisy estimate that
    # happens to sit between them.
    assert abs(theta_collapsed - THETA_CATASTROPHIC) > 10 * se_collapsed
    assert abs(theta_collapsed - THETA_GRADUAL) > 10 * se_collapsed


# ---------------------------------------------------------------------------
# Second enrichment axis: target's own state at the parent's last transition
# (states_at_last_parent_transition / s_{j|i}^{at_event}).
#
# Scenario (matches simulation_studies/run_study_ctbn_ablation_axis2.py):
# parent P (Healthy/Failed) fails and stresses child C's Degraded->Failed
# transition. Severity depends on whether C was already Degraded when P
# failed (severe, already-weakened) vs. still Working at that moment
# (mild) - both routed through the same current-trigger-state on P, so a
# current-state-only model cannot distinguish them.
# ---------------------------------------------------------------------------

Q_P2 = np.array([[-0.1, 0.1], [1.0, -1.0]])
Q_C2 = np.array([
    [-0.05, 0.05, 0.0],
    [0.30, -0.35, 0.05],
    [1.00, 0.00, -1.00],
])
THETA_MILD = 0.5      # tgt_at_event=0 (C Working when P failed)
THETA_SEVERE = 3.0    # tgt_at_event=1 (C already Degraded when P failed)


def _build_network_axis2():
    theta5d = np.zeros((2, 2, 3, 3, 3))
    theta5d[0, 1, 0, 1, 2] = THETA_MILD
    theta5d[0, 1, 1, 1, 2] = THETA_SEVERE

    net = Network()
    net.add_component(Component("P", Q_P2, trigger_states={1}))
    net.add_component(Component("C", Q_C2, trigger_states={2}))
    net.add_dependency("P", "C", theta5d)
    return net


def _simulate_axis2(n_reps, T_max, seed=0):
    trajectories = []
    for m in range(n_reps):
        net = _build_network_axis2()
        trajectories.append(simulate_gillespie(net, T_max=T_max, seed=seed + m))
    return trajectories


def test_axis2_missing_edge_raises():
    net = _build_network_axis2()
    with pytest.raises(ValueError, match="No edge"):
        compute_exposures_and_counts_by_tgt_at_event(net, [], "C", "P")


def test_axis2_stratified_exposures_sum_to_collapsed_exposures():
    """Same consistency check as the src_prev axis, for tgt_at_event."""
    net = _build_network_axis2()
    trajectories = _simulate_axis2(n_reps=5, T_max=2000.0, seed=1)

    exposures_c, counts_c = compute_exposures_and_counts(net, trajectories)
    exposures_e, counts_e = compute_exposures_and_counts_by_tgt_at_event(net, trajectories, "P", "C")

    for k in (0, 1, 2):
        for a in (0, 1):
            collapsed_T = exposures_c["C"].get((k, (a,)), 0.0)
            stratified_T = sum(
                v for (kk, tgt_ev, aa), v in exposures_e.items() if kk == k and aa == a
            )
            assert stratified_T == pytest.approx(collapsed_T, rel=1e-9, abs=1e-9)

    for k, l in [(1, 2)]:
        for a in (0, 1):
            collapsed_n = counts_c["C"].get((k, l, (a,)), 0)
            stratified_n = sum(
                v for (kk, ll, tgt_ev, aa), v in counts_e.items()
                if kk == k and ll == l and aa == a
            )
            assert stratified_n == collapsed_n


def test_axis2_enriched_estimator_recovers_per_regime_truth():
    trajectories = _simulate_axis2(n_reps=40, T_max=8000.0, seed=21)
    net = _build_network_axis2()

    exposures_e, counts_e = compute_exposures_and_counts_by_tgt_at_event(net, trajectories, "P", "C")
    results = estimate_theta_by_tgt_at_event(exposures_e, counts_e, 1, 2, [0, 1])

    theta_mild_hat, se_mild = results[0]
    theta_severe_hat, se_severe = results[1]

    assert abs(theta_mild_hat - THETA_MILD) < 4 * se_mild
    assert abs(theta_severe_hat - THETA_SEVERE) < 4 * se_severe
    assert theta_severe_hat > theta_mild_hat + 1.0


def test_axis2_collapsed_estimate_is_biased_away_from_both_true_values():
    trajectories = _simulate_axis2(n_reps=40, T_max=8000.0, seed=21)
    net = _build_network_axis2()

    exposures_c, counts_c = compute_exposures_and_counts(net, trajectories)
    T_0 = exposures_c["C"].get((1, (0,)), 0.0)
    T_1 = exposures_c["C"].get((1, (1,)), 0.0)
    n_0 = counts_c["C"].get((1, 2, (0,)), 0)
    n_1 = counts_c["C"].get((1, 2, (1,)), 0)
    theta_collapsed, se_collapsed = estimate_theta_single_parent(n_0, T_0, n_1, T_1, 1, 2)

    assert THETA_MILD < theta_collapsed < THETA_SEVERE
    assert abs(theta_collapsed - THETA_SEVERE) > 5 * se_collapsed
    assert abs(theta_collapsed - THETA_MILD) > 5 * se_collapsed

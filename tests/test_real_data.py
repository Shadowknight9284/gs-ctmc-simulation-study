"""Tests for the real-data ingestion pipeline (experiments/real_data.py)."""
import numpy as np
import pandas as pd
import pytest

from ctmc_network.core.component import Component
from ctmc_network.core.network import Network
from ctmc_network.simulation.gillespie import simulate_gillespie
from ctmc_network.estimation.data_prep import compute_exposures_and_counts
from ctmc_network.experiments.real_data import (
    trajectory_to_event_log,
    reconstruct_enriched_trajectory,
    infer_network_topology,
    estimate_Q_from_events,
)


def _build_dependent_network():
    net = Network()
    Q1 = np.array([[-0.05, 0.05], [0.5, -0.5]])
    Q2 = np.array([[-0.02, 0.02], [0.3, -0.3]])
    net.add_component(Component('G1', Q1, trigger_states={1}))
    net.add_component(Component('T1', Q2, trigger_states={1}))
    theta = np.array([[0.0, 0.4], [-0.2, 0.0]])
    net.add_dependency('G1', 'T1', theta)
    return net


def test_round_trip_preserves_exposures_and_counts():
    """
    Simulating a trajectory, exporting it to the documented flat CSV
    schema, and reconstructing it via reconstruct_enriched_trajectory
    (against the *same* network) must produce a Trajectory that yields
    identical exposures/counts to the original - i.e. the adapter must
    not lose or distort information the estimation pipeline depends on.
    """
    net_original = _build_dependent_network()
    traj_original = simulate_gillespie(net_original, T_max=5000.0, seed=7)

    event_df = trajectory_to_event_log(traj_original)
    assert set(event_df.columns) == {
        "timestamp", "component_id", "state_before", "state_after", "duration_seconds"
    }

    net_for_reconstruction = _build_dependent_network()
    traj_reconstructed = reconstruct_enriched_trajectory(
        event_df, net_for_reconstruction, T_max=traj_original.T_max
    )

    exposures_orig, counts_orig = compute_exposures_and_counts(net_original, [traj_original])
    exposures_recon, counts_recon = compute_exposures_and_counts(
        net_for_reconstruction, [traj_reconstructed]
    )

    for cid in net_original.components:
        assert counts_orig[cid] == counts_recon[cid]
        assert exposures_orig[cid].keys() == exposures_recon[cid].keys()
        for key in exposures_orig[cid]:
            assert exposures_orig[cid][key] == pytest.approx(exposures_recon[cid][key], rel=1e-9)


def test_infer_network_topology_recovers_baseline_rates():
    """infer_network_topology should recover Q reasonably close to the
    true generator from a large simulated event log."""
    net_true = _build_dependent_network()
    traj = simulate_gillespie(net_true, T_max=200_000.0, seed=11)
    event_df = trajectory_to_event_log(traj)

    net_inferred = infer_network_topology(event_df, edges=[('G1', 'T1')])

    for cid in ['G1', 'T1']:
        Q_true = net_true.components[cid].Q
        Q_hat = net_inferred.components[cid].Q
        assert Q_hat[0, 1] == pytest.approx(Q_true[0, 1], rel=0.15)
        assert Q_hat[1, 0] == pytest.approx(Q_true[1, 0], rel=0.15)

    # Placeholder theta on the inferred edge is exactly zero until fit.
    assert np.allclose(net_inferred.edges[('G1', 'T1')], 0.0)


def test_estimate_Q_from_events_matches_direct_mle():
    """estimate_Q_from_events (sliced per-component) must agree exactly
    with calling estimate_Q_mle directly on that same slice - it's a
    thin wrapper, not new estimation math."""
    net = _build_dependent_network()
    traj = simulate_gillespie(net, T_max=50_000.0, seed=3)
    event_df = trajectory_to_event_log(traj)

    from ctmc_network.estimation.q_estimator import estimate_Q_mle
    g1_df = event_df[event_df['component_id'] == 'G1']
    Q_direct, Q_se_direct, _ = estimate_Q_mle(g1_df, n_states=2)
    Q_hat, Q_se, _ = estimate_Q_from_events(event_df, 'G1', n_states=2)

    assert np.allclose(Q_hat, Q_direct)
    assert np.allclose(Q_se, Q_se_direct)
    assert np.allclose(Q_hat.sum(axis=1), 0.0, atol=1e-10)
    assert Q_hat[0, 1] > 0 and Q_hat[1, 0] > 0


def test_reconstruct_raises_on_missing_component():
    net = _build_dependent_network()
    event_df = pd.DataFrame({
        "timestamp": [0.0, 1.0],
        "component_id": ["G1", "G1"],
        "state_before": [0, 1],
        "state_after": [1, 0],
        "duration_seconds": [1.0, 1.0],
    })
    with pytest.raises(ValueError, match="No events found"):
        reconstruct_enriched_trajectory(event_df, net)


def test_reconstruct_raises_on_inconsistent_log():
    net = _build_dependent_network()
    event_df = pd.DataFrame({
        "timestamp": [0.0, 1.0, 2.0],
        "component_id": ["G1", "G1", "T1"],
        # Second G1 row claims state_before=1, but the first row already
        # transitioned G1 to state_after=1 -> 1 -> should be a no-op or
        # inconsistency depending on framing; make it a genuine mismatch:
        "state_before": [0, 0, 0],
        "state_after": [1, 0, 1],
        "duration_seconds": [1.0, 1.0, 2.0],
    })
    with pytest.raises(ValueError, match="inconsistency"):
        reconstruct_enriched_trajectory(event_df, net)

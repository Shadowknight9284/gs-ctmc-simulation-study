"""Tests for the joint path-likelihood estimator (no exogenous-parent
conditioning), estimation/joint_path_mle.py."""
import numpy as np
import pytest

from ctmc_network.core.component import Component
from ctmc_network.core.network import Network
from ctmc_network.simulation.gillespie import simulate_gillespie
from ctmc_network.estimation.data_prep import compute_exposures_and_counts
from ctmc_network.estimation.theta_estimator import estimate_theta_single_parent
from ctmc_network.estimation.joint_path_mle import (
    joint_path_log_likelihood,
    fit_joint_theta_mle,
)


def _build_unidirectional_network(lam=0.05, mu=1.0, theta=0.5):
    net = Network()
    Q = np.array([[-lam, lam], [mu, -mu]])
    net.add_component(Component('A', Q.copy(), trigger_states={1}))
    net.add_component(Component('B', Q.copy(), trigger_states={1}))
    net.add_dependency('A', 'B', np.array([[0.0, theta], [0.0, 0.0]]))
    return net


def _build_bidirectional_network(lam=0.05, mu=1.0, theta=0.5):
    net = Network()
    Q = np.array([[-lam, lam], [mu, -mu]])
    net.add_component(Component('A', Q.copy(), trigger_states={1}))
    net.add_component(Component('B', Q.copy(), trigger_states={1}))
    net.add_dependency('A', 'B', np.array([[0.0, theta], [0.0, 0.0]]))
    net.add_dependency('B', 'A', np.array([[0.0, theta], [0.0, 0.0]]))
    return net


def _exogenous_estimate(network, trajectory, target_cid):
    exposures, counts = compute_exposures_and_counts(network, [trajectory])
    T_0 = exposures[target_cid].get((0, (0,)), 0.0)
    T_1 = exposures[target_cid].get((0, (1,)), 0.0)
    n_0 = counts[target_cid].get((0, 1, (0,)), 0)
    n_1 = counts[target_cid].get((0, 1, (1,)), 0)
    theta_hat, se = estimate_theta_single_parent(n_0, T_0, n_1, T_1, 0, 1)
    return theta_hat


def test_joint_log_likelihood_is_finite_and_deterministic():
    net = _build_unidirectional_network()
    traj = simulate_gillespie(net, T_max=2000.0, seed=1)
    ll1 = joint_path_log_likelihood(net, traj, [0.5], [('A', 'B')])
    ll2 = joint_path_log_likelihood(net, traj, [0.5], [('A', 'B')])
    assert np.isfinite(ll1)
    assert ll1 == ll2

    # Log-likelihood at the true generating theta should exceed a wildly
    # wrong value, for the same trajectory.
    ll_wrong = joint_path_log_likelihood(net, traj, [-5.0], [('A', 'B')])
    assert ll1 > ll_wrong


def test_fit_joint_theta_mle_recovers_true_weight_no_feedback():
    """
    With no feedback (A -> B only), the joint MLE and the existing
    exogenous-conditional closed-form MLE target the same quantity and
    should agree closely - this is the sanity check that the new
    estimator isn't just numerically different, it's correctly
    generalizing the same likelihood.
    """
    true_theta = 0.5
    net = _build_unidirectional_network(theta=true_theta)
    traj = simulate_gillespie(net, T_max=30_000.0, seed=42)

    theta_hat, theta_se = fit_joint_theta_mle(net, traj, [('A', 'B')])
    exogenous_hat = _exogenous_estimate(net, traj, 'B')

    assert abs(theta_hat[0] - true_theta) < 4 * theta_se[0]
    assert abs(theta_hat[0] - exogenous_hat) < 0.15


def test_fit_joint_theta_mle_raises_for_unknown_edge():
    net = _build_unidirectional_network()
    traj = simulate_gillespie(net, T_max=1000.0, seed=0)
    with pytest.raises(ValueError, match="not found"):
        fit_joint_theta_mle(net, traj, [('B', 'A')])


def test_joint_mle_reduces_bidirectional_feedback_bias():
    """
    The paper's Section 7.4 finding: the exogenous-conditional estimator
    is biased under bidirectional feedback (parent and child mutually
    accelerate each other, so treating the parent's path as exogenous
    ignores that the child's own state also influences the parent).
    The joint path-likelihood estimator fits both directions'
    likelihood simultaneously through the true joint generator, so it
    should recover the shared true theta with smaller average bias than
    the exogenous estimator, averaged over several replications to
    average out simulation noise.
    """
    true_theta = 0.6
    n_reps = 8
    exogenous_errors = []
    joint_errors = []

    for seed in range(n_reps):
        net = _build_bidirectional_network(theta=true_theta)
        traj = simulate_gillespie(net, T_max=8000.0, seed=seed)

        exo_ab = _exogenous_estimate(net, traj, 'B')
        exo_ba = _exogenous_estimate(net, traj, 'A')
        exogenous_errors.append(abs(exo_ab - true_theta))
        exogenous_errors.append(abs(exo_ba - true_theta))

        net_for_joint = _build_bidirectional_network(theta=true_theta)
        theta_hat, _ = fit_joint_theta_mle(net_for_joint, traj, [('A', 'B'), ('B', 'A')])
        joint_errors.append(abs(theta_hat[0] - true_theta))
        joint_errors.append(abs(theta_hat[1] - true_theta))

    mean_exogenous_error = np.mean(exogenous_errors)
    mean_joint_error = np.mean(joint_errors)

    assert mean_joint_error < mean_exogenous_error

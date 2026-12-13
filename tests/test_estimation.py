"""Tests for parameter estimation correctness."""
import pytest
import numpy as np
import pandas as pd
from ctmc_network.estimation.q_estimator import estimate_Q_mle, estimate_Q_bayesian
from ctmc_network.estimation.theta_estimator import (
    estimate_theta_single_parent,
    estimate_theta_multi_parent,
    interaction_pairs,
)
from ctmc_network.estimation.bayesian import estimate_theta_map, estimate_theta_hierarchical_mcmc
from ctmc_network.estimation.separation import check_separation_single, check_separation_multi


def test_mle_q_recovers_true_rate():
    """MLE should recover true rate from large sample."""
    rng = np.random.default_rng(42)
    true_rate = 0.05  # lambda_01
    true_repair = 0.5  # lambda_10
    n_events = 500

    # Simulate sojourns
    rows = []
    state = 0
    for _ in range(n_events):
        if state == 0:
            dur = rng.exponential(1.0 / true_rate)
            rows.append({'state_before': 0, 'state_after': 1, 'duration_seconds': dur})
            state = 1
        else:
            dur = rng.exponential(1.0 / true_repair)
            rows.append({'state_before': 1, 'state_after': 0, 'duration_seconds': dur})
            state = 0

    df = pd.DataFrame(rows)
    Q_hat, Q_se, stats = estimate_Q_mle(df, n_states=2)

    assert abs(Q_hat[0, 1] - true_rate) < 0.01, (
        f"Q_hat[0,1]={Q_hat[0,1]:.4f}, true={true_rate}"
    )


def test_separation_raises_correctly():
    """n_1 == 0 with positive T_1 must raise ValueError."""
    with pytest.raises(ValueError, match="separation|events"):
        check_separation_single(n_0=100, T_0=1000.0,
                                 n_1=0, T_1=500.0)


def test_theta_mle_recovers_true_weight():
    """MLE for theta should recover log(1.5) from simulated data."""
    rng = np.random.default_rng(42)
    true_theta = np.log(1.5)  # 50% rate increase
    lambda_0 = 0.02
    lambda_1 = lambda_0 * np.exp(true_theta)

    T_0, T_1 = 10_000.0, 5_000.0
    n_0 = rng.poisson(lambda_0 * T_0)
    n_1 = rng.poisson(lambda_1 * T_1)

    theta_hat, se = estimate_theta_single_parent(n_0, T_0, n_1, T_1, 0, 1)
    assert abs(theta_hat - true_theta) < 3 * se, (
        f"theta_hat={theta_hat:.4f}, true={true_theta:.4f}, se={se:.4f}"
    )


def test_bayesian_q_posterior_mean_close_to_mle_with_large_sample():
    """With a large sample the weakly-informative Gamma(1,1) prior should
    be swamped by the data, so the Bayesian posterior mean should land
    close to the MLE, and the posterior generator must still be a valid
    generator (rows summing to zero)."""
    rng = np.random.default_rng(7)
    true_rate, true_repair = 0.05, 0.5
    rows = []
    state = 0
    for _ in range(2000):
        if state == 0:
            dur = rng.exponential(1.0 / true_rate)
            rows.append({'state_before': 0, 'state_after': 1, 'duration_seconds': dur})
            state = 1
        else:
            dur = rng.exponential(1.0 / true_repair)
            rows.append({'state_before': 1, 'state_after': 0, 'duration_seconds': dur})
            state = 0
    df = pd.DataFrame(rows)

    Q_hat, _, _ = estimate_Q_mle(df, n_states=2)
    Q_post, Q_post_std = estimate_Q_bayesian(df, n_states=2)

    assert abs(Q_post[0, 1] - Q_hat[0, 1]) < 0.01
    assert np.allclose(Q_post.sum(axis=1), 0.0, atol=1e-10)
    assert np.all(Q_post_std[0, 1] >= 0)


def test_theta_multi_parent_recovers_true_weights():
    """Two-parent log-linear Poisson regression should recover known
    theta values from data generated with no separation."""
    rng = np.random.default_rng(3)
    lambda_0 = 0.1
    true_theta = np.array([0.5, 0.8])
    T_config = 5000.0

    counts, exposures = {}, {}
    for a1 in (0, 1):
        for a2 in (0, 1):
            config = (a1, a2)
            rate = lambda_0 * np.exp(a1 * true_theta[0] + a2 * true_theta[1])
            counts[config] = int(rng.poisson(rate * T_config))
            exposures[config] = T_config

    theta_hat, theta_se, Q_hat, Q_se = estimate_theta_multi_parent(
        counts, exposures, n_parents=2, k=0, l=1, regularization='none'
    )
    assert np.allclose(theta_hat, true_theta, atol=3 * theta_se.max())
    assert abs(Q_hat - lambda_0) < 3 * Q_se


def test_theta_multi_parent_recovers_Q_without_all_inactive_period():
    """
    Dense-graph scenario: the all-parents-inactive configuration
    (0, 0, 0) NEVER occurs (zero exposure), so estimate_Q_mle's
    "baseline period" approach (Section 6.1's caveat) would have zero
    T_0 and fail. The joint GLM intercept must still recover Q_ul from
    the seven remaining (positive-exposure) configurations, since they
    retain full design-matrix rank without needing the missing one.
    Uses 3 parents (7 configs vs. 4 free parameters) rather than 2, so
    the fit is genuinely overdetermined instead of an exactly-saturated
    edge case.
    """
    rng = np.random.default_rng(5)
    lambda_0 = 0.08
    true_theta = np.array([0.6, 0.3, -0.4])
    T_config = 8000.0

    all_configs = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    counts, exposures = {}, {}
    for config in all_configs:
        if config == (0, 0, 0):
            exposures[config] = 0.0  # deliberately excluded: never inactive
            continue
        rate = lambda_0 * np.exp(np.dot(config, true_theta))
        counts[config] = int(rng.poisson(rate * T_config))
        exposures[config] = T_config

    theta_hat, theta_se, Q_hat, Q_se = estimate_theta_multi_parent(
        counts, exposures, n_parents=3, k=0, l=1, regularization='none'
    )
    assert not np.isnan(Q_hat)
    assert abs(Q_hat - lambda_0) < 4 * Q_se
    assert np.allclose(theta_hat, true_theta, atol=4 * theta_se.max())


def test_theta_map_recovers_true_weight_and_shrinks_to_prior():
    """MAP estimate should land near the MLE for well-powered data, and
    a strongly informative prior centered elsewhere should pull the
    estimate toward the prior mean."""
    n_0, T_0 = 500, 10_000.0
    n_1, T_1 = 300, 3_000.0  # n_1 >= 10, no UserWarning expected

    theta_map, post_std = estimate_theta_map(n_0, T_0, n_1, T_1,
                                              prior_mean=0.0, prior_std=1.0)
    lambda_0 = n_0 / T_0
    lambda_1 = n_1 / T_1
    theta_mle = np.log(lambda_1 / lambda_0)
    assert abs(theta_map - theta_mle) < 3 * post_std

    # A tight prior centered far from the MLE should visibly pull the MAP.
    theta_map_tight_prior, _ = estimate_theta_map(
        n_0, T_0, n_1, T_1, prior_mean=-5.0, prior_std=0.01
    )
    assert theta_map_tight_prior < theta_map


def test_theta_map_warns_when_n1_below_ten():
    with pytest.warns(UserWarning, match="Laplace approximation"):
        estimate_theta_map(n_0=50, T_0=1000.0, n_1=5, T_1=500.0)


def test_check_separation_multi_detects_zero_count_active_row():
    X = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]])
    y_separated = np.array([10, 0, 12, 20])  # row 1 has a parent active, y==0
    assert check_separation_multi(X, y_separated, n_parents=2) is True


def test_check_separation_multi_false_for_well_posed_data():
    X = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]])
    y_ok = np.array([10, 15, 12, 20])
    assert check_separation_multi(X, y_ok, n_parents=2) is False


def test_interaction_pairs_ordering():
    assert interaction_pairs(2) == [(0, 1)]
    assert interaction_pairs(3) == [(0, 1), (0, 2), (1, 2)]
    assert interaction_pairs(1) == []


def test_theta_multi_parent_recovers_interaction_terms():
    """
    With include_interactions=True, a synergistic pairwise effect
    (parents 0 and 2 together accelerate the rate far more than the sum
    of their individual effects) must be recovered as a positive
    interaction coefficient, not absorbed incorrectly into the main
    effects. Uses 4 parents (16 configs vs. 11 free parameters: 1
    intercept + 4 main effects + 6 interactions) so the fit has several
    residual degrees of freedom rather than being exactly saturated.
    """
    rng = np.random.default_rng(9)
    lambda_0 = 0.05
    true_main = np.array([0.3, 0.2, 0.4, 0.1])
    true_interactions = {(0, 1): 0.0, (0, 2): 0.9, (0, 3): 0.0, (1, 2): 0.0, (1, 3): 0.0, (2, 3): 0.0}
    pairs = interaction_pairs(4)
    true_interaction_vec = np.array([true_interactions[p] for p in pairs])
    T_config = 20_000.0

    counts, exposures = {}, {}
    for a0 in (0, 1):
        for a1 in (0, 1):
            for a2 in (0, 1):
                for a3 in (0, 1):
                    config = (a0, a1, a2, a3)
                    main_term = np.dot(config, true_main)
                    inter_term = sum(
                        true_interactions[(i, j)] * config[i] * config[j] for i, j in pairs
                    )
                    rate = lambda_0 * np.exp(main_term + inter_term)
                    counts[config] = int(rng.poisson(rate * T_config))
                    exposures[config] = T_config

    theta_hat, theta_se, Q_hat, Q_se = estimate_theta_multi_parent(
        counts, exposures, n_parents=4, k=0, l=1,
        regularization='none', include_interactions=True,
    )
    assert theta_hat.shape == (4 + len(pairs),)
    main_hat, inter_hat = theta_hat[:4], theta_hat[4:]
    main_se, inter_se = theta_se[:4], theta_se[4:]

    assert np.allclose(main_hat, true_main, atol=4 * main_se.max())
    assert np.allclose(inter_hat, true_interaction_vec, atol=4 * inter_se.max())
    # The (0, 2) synergy must be clearly detected as positive and large.
    idx_02 = pairs.index((0, 2))
    assert inter_hat[idx_02] > 5 * inter_se[idx_02]


def test_theta_multi_parent_supports_graded_continuous_activation():
    """
    counts/exposures keys need not be binary - a continuous stress
    level in [0, 1] (e.g. externally measured) must fit correctly
    through the same Poisson GLM machinery, recovering the true
    per-unit log-rate slope.
    """
    rng = np.random.default_rng(13)
    lambda_0 = 0.1
    true_theta = np.array([1.2])  # per-unit-stress log-rate slope
    T_config = 5000.0

    stress_levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    counts, exposures = {}, {}
    for s in stress_levels:
        config = (s,)
        rate = lambda_0 * np.exp(s * true_theta[0])
        counts[config] = int(rng.poisson(rate * T_config))
        exposures[config] = T_config

    theta_hat, theta_se, Q_hat, Q_se = estimate_theta_multi_parent(
        counts, exposures, n_parents=1, k=0, l=1, regularization='none'
    )
    assert abs(theta_hat[0] - true_theta[0]) < 4 * theta_se[0]
    assert abs(Q_hat - lambda_0) < 4 * Q_se


def test_hierarchical_mcmc_pooling_beats_independent_map_under_sparse_data():
    """
    Six fleet instances share a true population mean (0.5) far from a
    generic fixed prior's mean (0.0). Each instance has sparse data
    (small n_1), so an independent MAP fit with a population-uninformed
    N(0, 1) prior gets pulled toward the wrong place, while the
    hierarchical model learns the population mean from the pooled data
    and correctly pulls each instance toward ~0.5 instead. Mean squared
    error across instances must be lower for the hierarchical estimate.
    """
    rng = np.random.default_rng(21)
    true_mu_pop = 0.5
    true_tau_pop = 0.15
    lambda_0 = 0.05
    n_instances = 6

    true_thetas = rng.normal(true_mu_pop, true_tau_pop, size=n_instances)
    instance_data = []
    for theta_m in true_thetas:
        T_0, T_1 = 2000.0, 200.0  # short affected-window exposure -> sparse n_1
        n_0 = rng.poisson(lambda_0 * T_0)
        n_1 = rng.poisson(lambda_0 * np.exp(theta_m) * T_1)
        instance_data.append((n_0, T_0, n_1, T_1))

    theta_samples, mu_samples, tau_samples = estimate_theta_hierarchical_mcmc(
        instance_data, n_samples=3000, n_warmup=1000, seed=7,
    )
    hierarchical_hat = theta_samples.mean(axis=0)

    independent_hat = np.array([
        estimate_theta_map(n_0, T_0, n_1, T_1, prior_mean=0.0, prior_std=1.0)[0]
        for (n_0, T_0, n_1, T_1) in instance_data
    ])

    mse_hierarchical = np.mean((hierarchical_hat - true_thetas) ** 2)
    mse_independent = np.mean((independent_hat - true_thetas) ** 2)

    assert mse_hierarchical < mse_independent
    # The learned population mean should land near the true 0.5, not
    # near the independent prior's 0.0.
    assert abs(mu_samples.mean() - true_mu_pop) < 3 * mu_samples.std()


def test_hierarchical_mcmc_rejects_empty_fleet():
    with pytest.raises(ValueError, match="at least one instance"):
        estimate_theta_hierarchical_mcmc([])


# --- Phase 0: exact MLE-existence check and MAP under separation ---------------

def test_poisson_mle_existence_single_zero_cell_is_not_separation():
    from ctmc_network.estimation.separation import check_poisson_mle_existence
    X = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]])
    # The three positive rows pin down all three parameters, so the MLE exists
    # even though one configuration has zero events.
    assert check_poisson_mle_existence(X, np.array([10, 0, 12, 20])) is True
    import statsmodels.api as sm
    fit = sm.GLM(np.array([10, 0, 12, 20]), X, family=sm.families.Poisson()).fit()
    assert np.all(np.isfinite(fit.params)) and np.all(np.abs(fit.params) < 50)


def test_poisson_mle_existence_detects_true_separation():
    from ctmc_network.estimation.separation import check_poisson_mle_existence
    X = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]])
    # No events whenever parent 1 is active: theta_1 -> -inf.
    assert check_poisson_mle_existence(X, np.array([10, 0, 12, 0])) is False
    assert check_poisson_mle_existence(np.array([[1, 0], [1, 1]]), np.array([5, 0])) is False
    assert check_poisson_mle_existence(X, np.array([10, 15, 12, 20])) is True


def test_theta_map_finite_when_n1_is_zero():
    import warnings
    from scipy.optimize import minimize_scalar
    n_0, T_0, n_1, T_1 = 50, 500.0, 0, 50.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theta_map, post_sd = estimate_theta_map(n_0, T_0, n_1, T_1, prior_mean=0.0, prior_std=1.0)
    assert np.isfinite(theta_map) and np.isfinite(post_sd) and post_sd > 0
    lam0 = n_0 / T_0
    direct = minimize_scalar(lambda t: lam0 * T_1 * np.exp(t) + 0.5 * t ** 2,
                             bounds=(-20, 20), method="bounded").x
    assert theta_map == pytest.approx(direct, abs=1e-5)
    assert theta_map < 0  # no events while active pulls theta below the prior mean

# --- Firth convergence is never silent -------------------------------------------

# A design from a simulation sweep (chain family, child C012, step 0). The earlier
# BFGS implementation returned theta = -29.5 with SE ~ 1e4 here while reporting
# success. The design is saturated (3 configurations, 3 parameters), so the Firth
# estimate is known exactly: every fitted mean equals y + 1/2.
_FIRTH_BAD_X = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
_FIRTH_BAD_Y = np.array([128.0, 0.0, 0.0])
_FIRTH_BAD_T = np.array([6568.0736753352385, 37.83611676726244, 20.002169797838175])


def test_firth_matches_exact_solution_on_saturated_separated_design():
    import warnings
    from ctmc_network.estimation.theta_estimator import _firth_poisson
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        beta, se = _firth_poisson(_FIRTH_BAD_X, _FIRTH_BAD_Y, np.log(_FIRTH_BAD_T), 2)
    rate = (_FIRTH_BAD_Y + 0.5) / _FIRTH_BAD_T
    expected = np.array([np.log(rate[0]), np.log(rate[1] / rate[0]), np.log(rate[2] / rate[0])])
    np.testing.assert_allclose(beta, expected, atol=1e-8)
    assert beta[1] == pytest.approx(-0.3924, abs=1e-4)
    assert np.all(se < 2)


def test_firth_warns_on_rank_deficient_design():
    from ctmc_network.estimation.theta_estimator import FirthConvergenceWarning, _firth_poisson
    X = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])  # parents always active together
    with pytest.warns(FirthConvergenceWarning, match="rank-deficient"):
        _firth_poisson(X, np.array([10.0, 0.0]), np.log(np.array([100.0, 20.0])), 2)


def test_firth_does_not_warn_on_a_well_behaved_separated_fit():
    import warnings
    from ctmc_network.estimation.theta_estimator import _firth_poisson
    X = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]], float)
    y = np.array([40.0, 0.0, 30.0, 0.0])
    T = np.array([400.0, 50.0, 300.0, 40.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        beta, se = _firth_poisson(X, y, np.log(T), 2)
    assert np.all(np.isfinite(beta)) and np.all(se < 10)


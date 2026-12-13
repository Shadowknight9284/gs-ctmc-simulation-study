"""
Bayesian MAP estimate of theta via Laplace approximation.

CORRECT FORMULA (after peer review correction):

    theta_MAP = (sigma0^{-2} * mu0 + n1 * theta_MLE) / (sigma0^{-2} + n1)

where:
    n1 = number of transitions k→l during affected windows
    sigma0, mu0 = prior standard deviation and mean

The observed Fisher information is I_{theta} = n1 (NOT n1^2/T1).

Derivation:
    log-likelihood: ell(theta) = n1*theta - T1*lambda0*exp(theta) + const
    d^2 ell / d theta^2 = -T1*lambda0*exp(theta)|_{theta_MLE} = -n1
    => I_{theta} = n1

Posterior variance:
    Var(theta_MAP) approx 1 / (sigma0^{-2} + n1)

Validity: Laplace approximation reliable for n1 >= 10.
For n1 < 10, use MCMC (Metropolis-Hastings with Gaussian proposals).
"""

import numpy as np
from typing import List, Optional, Tuple
import warnings


def estimate_theta_map(
    n_0: int, T_0: float,
    n_1: int, T_1: float,
    prior_mean: float = 0.0,
    prior_std: float = 1.0,
) -> Tuple[float, float]:
    """
    MAP estimate of theta via Gaussian Laplace approximation.

    Parameters
    ----------
    n_0, T_0 : int, float   Baseline regime counts and exposure
    n_1, T_1 : int, float   Affected regime counts and exposure
    prior_mean : float      mu_0 (default 0.0: no prior influence assumed)
    prior_std : float       sigma_0 (default 1.0: weakly informative)

    Returns
    -------
    theta_map : float
        Posterior mode (MAP estimate).
    posterior_std : float
        Posterior standard deviation (Laplace approximation).

    Warns
    -----
    UserWarning if n_1 < 10 (Laplace approximation may be unreliable).
    """
    if n_1 < 10:
        warnings.warn(
            f"n_1 = {n_1} < 10. The Laplace approximation of the posterior "
            "for theta may be unreliable due to right-skewed posterior. "
            "Consider using MCMC (estimate_theta_mcmc) instead.",
            UserWarning,
            stacklevel=2,
        )

    if n_0 == 0 or T_0 <= 0 or T_1 <= 0:
        raise ValueError("Insufficient data: n_0=0 or zero exposure.")

    # MLE
    lambda_0 = n_0 / T_0

    if n_1 == 0:
        # Separation: the MLE diverges to -inf, so the Laplace formula below
        # (centered at the MLE, precision I_theta = n_1 = 0) is undefined and
        # used to return NaN. Instead, maximize the log-posterior directly,
        # with the same plug-in lambda_0:
        #   n_1*theta - lambda_0*T_1*exp(theta) - (theta - mu_0)^2 / (2 sigma_0^2),
        # which is strictly concave, so the mode is unique and finite.
        # Posterior SD from the curvature at the mode.
        from scipy.optimize import minimize_scalar

        def neg_log_post(theta):
            return -(-lambda_0 * T_1 * np.exp(theta)
                     - 0.5 * ((theta - prior_mean) / prior_std) ** 2)

        res = minimize_scalar(neg_log_post,
                              bounds=(prior_mean - 50 * prior_std, prior_mean + 50 * prior_std),
                              method="bounded", options={"xatol": 1e-10})
        theta_map = float(res.x)
        curvature = lambda_0 * T_1 * np.exp(theta_map) + 1.0 / prior_std ** 2
        return theta_map, float(1.0 / np.sqrt(curvature))

    lambda_1 = n_1 / T_1
    theta_mle = np.log(lambda_1 / lambda_0)

    # Correct Fisher information: I_{theta} = n_1
    # (NOT n_1^2/T_1 — see docstring for derivation)
    I_theta = n_1

    # Prior precision
    prior_precision = 1.0 / (prior_std ** 2)

    # MAP (Gaussian posterior approximation)
    posterior_precision = prior_precision + I_theta
    theta_map = (prior_precision * prior_mean + I_theta * theta_mle) / posterior_precision
    posterior_std = 1.0 / np.sqrt(posterior_precision)

    return theta_map, posterior_std


def estimate_theta_mcmc(
    n_0: int, T_0: float,
    n_1: int, T_1: float,
    prior_mean: float = 0.0,
    prior_std: float = 1.0,
    n_samples: int = 10_000,
    n_warmup: int = 1_000,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, float, float]:
    """
    MCMC (Metropolis-Hastings) posterior samples for theta.

    Recommended when n_1 < 10 (Laplace approximation unreliable).

    Model:
        lambda_0 ~ Gamma(n_0, T_0)  [posterior after flat prior]
        lambda_1 = lambda_0 * exp(theta)
        theta ~ Normal(prior_mean, prior_std^2)  [prior]
        n_1 | lambda_1, T_1 ~ Poisson(lambda_1 * T_1)  [likelihood]

    Uses log(lambda_0) and theta as parameters; Gaussian random walk proposals.

    Returns
    -------
    samples : np.ndarray, shape (n_samples,)
        Posterior samples of theta.
    post_mean : float
    post_std : float
    """
    rng = np.random.default_rng(seed)

    # Initialize at MLE
    lambda_0_init = n_0 / T_0 if T_0 > 0 else 1.0
    lambda_1_init = n_1 / T_1 if T_1 > 0 and n_1 > 0 else lambda_0_init
    theta_init = np.log(lambda_1_init / lambda_0_init) if lambda_0_init > 0 else 0.0

    def log_posterior(theta):
        lambda_1 = lambda_0_init * np.exp(theta)  # Condition on MLE lambda_0
        if lambda_1 <= 0:
            return -np.inf
        log_lik = n_1 * np.log(lambda_1) - lambda_1 * T_1
        log_prior = -0.5 * ((theta - prior_mean) / prior_std) ** 2
        return log_lik + log_prior

    samples = []
    theta_curr = theta_init
    log_p_curr = log_posterior(theta_curr)
    proposal_std = 0.5

    for i in range(n_warmup + n_samples):
        theta_prop = theta_curr + rng.normal(0, proposal_std)
        log_p_prop = log_posterior(theta_prop)

        log_ratio = log_p_prop - log_p_curr
        if np.log(rng.uniform()) < log_ratio:
            theta_curr = theta_prop
            log_p_curr = log_p_prop

        if i >= n_warmup:
            samples.append(theta_curr)

    samples = np.array(samples)
    return samples, samples.mean(), samples.std()


def estimate_theta_hierarchical_mcmc(
    instance_data: List[Tuple[int, float, int, float]],
    mu0: float = 0.0,
    sigma0: float = 2.0,
    a0: float = 2.0,
    b0: float = 1.0,
    n_samples: int = 5_000,
    n_warmup: int = 1_000,
    proposal_std: float = 0.3,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Hierarchical (fleet-level) MCMC for theta across multiple instances
    of a "same type" component - addresses paper Section 8.3's
    limitation 5 (parameter homogeneity across instances). Rather than
    assuming every instance shares identical theta, or fitting each
    instance in complete isolation (as estimate_theta_map/
    estimate_theta_mcmc do, one instance at a time), instances are
    partially pooled through a shared population distribution
    theta_m ~ Normal(mu_pop, tau_pop^2), estimated jointly with the
    per-instance thetas. Instances with sparse data get pulled toward
    the fleet's estimated population mean (which is informed by every
    instance's data); instances with ample data are barely pulled from
    their own MLE. This differs from estimate_theta_map's shrinkage,
    which pulls toward a fixed, arbitrary prior_mean regardless of what
    the rest of the fleet's data actually looks like.

    Fit via Metropolis-within-Gibbs, extending the single-instance
    Metropolis-Hastings pattern in estimate_theta_mcmc: each instance's
    theta_m is updated via a Metropolis step (the Poisson likelihood
    isn't conjugate to a Normal prior), while the population
    hyperparameters (mu_pop, tau_pop^2) are updated via exact Gibbs
    steps - standard conjugate Normal / Inverse-Gamma updates for a
    normal population model, given the current {theta_m}.

    Parameters
    ----------
    instance_data : list of (n_0, T_0, n_1, T_1)
        One tuple per fleet instance - the same sufficient statistics
        estimate_theta_single_parent/estimate_theta_mcmc use. Each
        instance's lambda_0 is fixed at its plug-in estimate n_0/T_0
        (same convention as estimate_theta_mcmc), not jointly sampled.
    mu0, sigma0 : float
        Hyperprior on the population mean: mu_pop ~ Normal(mu0, sigma0^2).
    a0, b0 : float
        Hyperprior on the population variance:
        tau_pop^2 ~ InverseGamma(a0, b0).
    proposal_std : float
        Random-walk proposal std for each instance's Metropolis step.

    Returns
    -------
    theta_samples : np.ndarray, shape (n_samples, n_instances)
        Posterior samples of each instance's theta.
    mu_pop_samples : np.ndarray, shape (n_samples,)
        Posterior samples of the population mean.
    tau_pop_samples : np.ndarray, shape (n_samples,)
        Posterior samples of the population standard deviation.
    """
    rng = np.random.default_rng(seed)
    n_instances = len(instance_data)
    if n_instances == 0:
        raise ValueError("instance_data must contain at least one instance.")

    lambda_0 = np.zeros(n_instances)
    n_1_arr = np.zeros(n_instances)
    T_1_arr = np.zeros(n_instances)
    theta_curr = np.zeros(n_instances)
    for m, (n_0, T_0, n_1, T_1) in enumerate(instance_data):
        if T_0 <= 0:
            raise ValueError(f"Instance {m}: T_0 must be > 0.")
        lambda_0[m] = n_0 / T_0
        n_1_arr[m] = n_1
        T_1_arr[m] = T_1
        if n_1 > 0 and T_1 > 0 and lambda_0[m] > 0:
            theta_curr[m] = np.log((n_1 / T_1) / lambda_0[m])

    def instance_log_lik(theta_m: float, m: int) -> float:
        lam1 = lambda_0[m] * np.exp(theta_m)
        if lam1 <= 0 or not np.isfinite(lam1):
            return -np.inf
        return n_1_arr[m] * np.log(lam1) - lam1 * T_1_arr[m]

    mu_pop = mu0
    tau_pop = float(np.sqrt(b0 / a0))

    theta_samples = np.zeros((n_samples, n_instances))
    mu_samples = np.zeros(n_samples)
    tau_samples = np.zeros(n_samples)

    for it in range(n_warmup + n_samples):
        # Metropolis step: update each instance's theta_m given (mu_pop, tau_pop).
        for m in range(n_instances):
            prop = theta_curr[m] + rng.normal(0, proposal_std)
            log_p_curr = instance_log_lik(theta_curr[m], m) \
                - 0.5 * ((theta_curr[m] - mu_pop) / tau_pop) ** 2
            log_p_prop = instance_log_lik(prop, m) \
                - 0.5 * ((prop - mu_pop) / tau_pop) ** 2
            if np.log(rng.uniform()) < log_p_prop - log_p_curr:
                theta_curr[m] = prop

        # Gibbs step: mu_pop | {theta_m}, tau_pop ~ Normal (conjugate).
        post_precision = 1.0 / sigma0 ** 2 + n_instances / tau_pop ** 2
        post_mean = (mu0 / sigma0 ** 2 + theta_curr.sum() / tau_pop ** 2) / post_precision
        mu_pop = rng.normal(post_mean, np.sqrt(1.0 / post_precision))

        # Gibbs step: tau_pop^2 | {theta_m}, mu_pop ~ InverseGamma (conjugate).
        a_post = a0 + n_instances / 2.0
        b_post = b0 + 0.5 * np.sum((theta_curr - mu_pop) ** 2)
        tau_pop_sq = 1.0 / rng.gamma(a_post, 1.0 / b_post)
        tau_pop = float(np.sqrt(tau_pop_sq))

        if it >= n_warmup:
            idx = it - n_warmup
            theta_samples[idx] = theta_curr
            mu_samples[idx] = mu_pop
            tau_samples[idx] = tau_pop

    return theta_samples, mu_samples, tau_samples

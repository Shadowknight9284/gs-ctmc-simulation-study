"""
Proportional Hazards (PH) assumption test.

Tests whether the rate ratio exp(theta_{ij}^{kl}) is constant
throughout the trigger-state occupancy period.

CORRECT METHOD: Schoenfeld residuals / time-by-covariate interaction test.
NOT the log-rank test (which tests equality of survival curves, not PH).

Test procedure:
    1. Fit extended model: lambda_tilde = Q[k,l] * exp(theta + gamma*t)
    2. Test H0: gamma = 0 via likelihood ratio test (chi-squared, df=1)
    3. If H0 rejected at alpha=0.05: rate ratio is time-varying.
       Use piecewise-constant theta or a time-varying weight model.
"""

import numpy as np
from scipy import stats
from typing import Optional


def proportional_hazards_test(
    event_times_affected: np.ndarray,
    event_counts_affected: np.ndarray,
    exposure_baseline: float,
    n_baseline: int,
    alpha: float = 0.05,
) -> dict:
    """
    Likelihood ratio test for the PH assumption on a single edge.

    Tests H0: gamma = 0 in:
        log(lambda_tilde(t)) = log(Q[k,l]) + theta + gamma * t

    Parameters
    ----------
    event_times_affected : np.ndarray
        Event times during affected windows (when parent is in trigger state).
    event_counts_affected : np.ndarray
        Cumulative event counts at each time point.
    exposure_baseline : float
        Total exposure time in baseline regime.
    n_baseline : int
        Total event count in baseline regime.
    alpha : float
        Significance level for the test.

    Returns
    -------
    dict with keys:
        'gamma_hat' : float         Estimated time coefficient
        'LR_statistic' : float      Likelihood ratio test statistic
        'p_value' : float
        'ph_holds' : bool           True if H0 not rejected
        'recommendation' : str      What to do if PH fails
    """
    from scipy.optimize import minimize

    if len(event_times_affected) < 5:
        return {
            'gamma_hat': np.nan,
            'LR_statistic': np.nan,
            'p_value': np.nan,
            'ph_holds': None,
            'recommendation': 'Insufficient data for PH test (< 5 events in affected window).',
        }

    lambda_0_hat = n_baseline / exposure_baseline if exposure_baseline > 0 else 1e-6
    n_1 = len(event_times_affected)
    T_1 = event_times_affected[-1] - event_times_affected[0] if len(event_times_affected) > 1 else 1.0

    # Null model log-likelihood (gamma=0, only theta)
    theta_null = np.log(n_1 / (T_1 * lambda_0_hat)) if T_1 > 0 and n_1 > 0 else 0.0
    ll_null = n_1 * theta_null - lambda_0_hat * np.exp(theta_null) * T_1

    # Alternative model log-likelihood (theta + gamma*t) using the exact Poisson process integrated rate
    def neg_log_lik(params):
        theta, gamma = params
        t = event_times_affected - event_times_affected[0]
        
        # Exact Poisson process log-likelihood:
        # log_lik = sum_i (theta + gamma * t_i) - lambda_0_hat * exp(theta) * integral_0_T1(exp(gamma * t))
        if abs(gamma) < 1e-8:
            integral = T_1
        else:
            gT = gamma * T_1
            # Prevent float overflow during optimization search
            if gT > 50.0:
                integral = np.exp(50.0) / gamma
            elif gT < -50.0:
                integral = -1.0 / gamma
            else:
                integral = (np.exp(gT) - 1.0) / gamma
                
        log_lik = n_1 * theta + gamma * np.sum(t) - lambda_0_hat * np.exp(theta) * integral
        return -log_lik

    # Bound gamma during optimization to ensure numerical stability
    bounds = [(None, None), (-10.0 / T_1, 10.0 / T_1)]
    result = minimize(neg_log_lik, [theta_null, 0.0], method='L-BFGS-B', bounds=bounds)
    
    ll_alt = -result.fun
    gamma_hat = result.x[1]

    # Ensure LR is non-negative (numerical precision can sometimes make it slightly negative near gamma=0)
    LR = max(0.0, 2 * (ll_alt - ll_null))
    p_value = stats.chi2.sf(LR, df=1)
    ph_holds = p_value >= alpha

    recommendation = (
        "PH assumption holds. Constant theta is appropriate."
        if ph_holds else
        f"PH assumption violated (p={p_value:.4f}). "
        "The rate ratio changes over time during trigger-state occupancy. "
        "Consider: (a) piecewise-constant theta, or "
        "(b) time-varying weight theta(t) = theta_0 + gamma*t."
    )

    return {
        'gamma_hat': gamma_hat,
        'LR_statistic': LR,
        'p_value': p_value,
        'ph_holds': ph_holds,
        'recommendation': recommendation,
    }

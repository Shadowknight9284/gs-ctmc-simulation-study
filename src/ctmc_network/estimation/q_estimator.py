"""
MLE estimation of generator matrix Q from event log data.

Method: Maximum Likelihood Estimation (closed-form for CTMC)

Given observed transitions:
    Q_hat[k,l] = n_{kl} / T_k    for k != l
    Q_hat[k,k] = -sum_{l!=k} Q_hat[k,l]

where:
    n_{kl} = number of observed k→l transitions
    T_k    = total time spent in state k

Standard error (from Poisson counting process):
    SE(Q_hat[k,l]) = sqrt(n_{kl}) / T_k = sqrt(Q_hat[k,l] / T_k)
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple


def estimate_Q_mle(
    event_df: pd.DataFrame,
    n_states: int,
    state_col: str = 'state_before',
    next_state_col: str = 'state_after',
    duration_col: str = 'duration_seconds',
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Estimate generator matrix Q from a component's event log via MLE.

    Parameters
    ----------
    event_df : pd.DataFrame
        Event log with columns [state_before, state_after, duration_seconds].
        Each row represents one sojourn: the component was in state_before
        for duration_seconds before transitioning to state_after.
    n_states : int
        Number of states.
    state_col, next_state_col, duration_col : str
        Column names.

    Returns
    -------
    Q_hat : np.ndarray, shape (n_states, n_states)
        MLE estimate of generator matrix.
    Q_se : np.ndarray, shape (n_states, n_states)
        Standard errors for off-diagonal entries.
        SE[k,l] = sqrt(Q_hat[k,l] / T_k).
    stats : dict
        Per-(k,l) pair: {'n_kl': int, 'T_k': float, 'rate': float, 'se': float}

    Notes
    -----
    Minimum recommended data: >= 10 transitions per (k,l) pair.
    For < 10 transitions, use estimate_Q_bayesian() instead.
    """
    Q_hat = np.zeros((n_states, n_states))
    Q_se = np.zeros((n_states, n_states))
    stats = {}

    # Compute T_k: total time in each state
    T_k = np.zeros(n_states)
    for k in range(n_states):
        mask = event_df[state_col] == k
        T_k[k] = event_df.loc[mask, duration_col].sum()

    # Compute n_{kl}: transition counts
    for k in range(n_states):
        for l in range(n_states):
            if k == l:
                continue
            mask = (event_df[state_col] == k) & (event_df[next_state_col] == l)
            n_kl = int(mask.sum())

            if T_k[k] > 0:
                rate = n_kl / T_k[k]
                se = np.sqrt(rate / T_k[k]) if rate > 0 else 0.0
            else:
                rate = 0.0
                se = 0.0

            Q_hat[k, l] = rate
            Q_se[k, l] = se
            stats[(k, l)] = {'n_kl': n_kl, 'T_k': T_k[k], 'rate': rate, 'se': se}

    # Compute diagonal
    for k in range(n_states):
        Q_hat[k, k] = -Q_hat[k, [l for l in range(n_states) if l != k]].sum()

    return Q_hat, Q_se, stats


def estimate_Q_bayesian(
    event_df: pd.DataFrame,
    n_states: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bayesian posterior mean estimate of Q using Gamma conjugate prior.

    Model: n_{kl} | lambda_{kl}, T_k ~ Poisson(lambda_{kl} * T_k)
    Prior: lambda_{kl} ~ Gamma(alpha, beta)   [shape, rate parameterization]
    Posterior: lambda_{kl} | data ~ Gamma(alpha + n_{kl}, beta + T_k)
    Posterior mean: (alpha + n_{kl}) / (beta + T_k)

    Parameters
    ----------
    prior_alpha : float
        Gamma prior shape. Default 1.0 (weakly informative).
    prior_beta : float
        Gamma prior rate. Default 1.0.

    Returns
    -------
    Q_post_mean : np.ndarray
        Posterior mean generator matrix.
    Q_post_std : np.ndarray
        Posterior standard deviation (off-diagonal only).
    """
    _, _, stats = estimate_Q_mle(event_df, n_states, **kwargs)
    Q_post = np.zeros((n_states, n_states))
    Q_post_std = np.zeros((n_states, n_states))

    for k in range(n_states):
        for l in range(n_states):
            if k == l:
                continue
            s = stats[(k, l)]
            alpha_post = prior_alpha + s['n_kl']
            beta_post = prior_beta + s['T_k']
            Q_post[k, l] = alpha_post / beta_post
            Q_post_std[k, l] = np.sqrt(alpha_post) / beta_post  # std of Gamma

    for k in range(n_states):
        Q_post[k, k] = -Q_post[k, [l for l in range(n_states) if l != k]].sum()

    return Q_post, Q_post_std

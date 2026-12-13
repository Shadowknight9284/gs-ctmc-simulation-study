"""
Cascade validation: compare simulated vs. observed cascade statistics.

Validation metrics:
1. Cascade frequency ratio: sim_freq / obs_freq (target: 0.5 to 2.0)
2. Cascade delay distribution: two-sample KS test (consistent with, not confirms)
3. Cascade size distribution: simulated vs. observed histogram
"""

import numpy as np
from scipy import stats
from typing import List, Dict, Optional


def validate_cascade_frequency(
    observed_cascades: List[dict],
    simulated_cascades: List[dict],
    T_obs: float,
    T_sim: float,
) -> Dict:
    """
    Compare cascade frequencies between observed and simulated data.

    Parameters
    ----------
    observed_cascades, simulated_cascades : list of cascade dicts
    T_obs, T_sim : float   Observation horizons

    Returns
    -------
    dict with frequency_ratio, z_test_p_value, passes
    """
    rate_obs = len(observed_cascades) / T_obs if T_obs > 0 else 0.0
    rate_sim = len(simulated_cascades) / T_sim if T_sim > 0 else 0.0

    freq_ratio = rate_sim / rate_obs if rate_obs > 0 else np.nan
    passes = 0.5 <= freq_ratio <= 2.0

    return {
        'rate_observed': rate_obs,
        'rate_simulated': rate_sim,
        'frequency_ratio': freq_ratio,
        'passes': passes,
        'interpretation': (
            f"Ratio {freq_ratio:.2f} {'within' if passes else 'outside'} "
            "acceptable range [0.5, 2.0]."
        ),
    }


def ks_test_cascade_delays(
    observed_delays: np.ndarray,
    simulated_delays: np.ndarray,
) -> Dict:
    """
    Two-sample KS test on cascade delay distributions.

    NOTE: A non-significant KS test is consistent with the same distribution,
    NOT a confirmation that they are identical. Large samples will always
    reject; small samples lack power. Report the KS statistic and p-value;
    do not claim the test 'confirms' exponential or any distribution.

    Returns
    -------
    dict with ks_statistic, p_value, interpretation
    """
    if len(observed_delays) < 5 or len(simulated_delays) < 5:
        return {
            'ks_statistic': np.nan,
            'p_value': np.nan,
            'interpretation': 'Insufficient data for KS test (< 5 samples).',
        }

    ks_stat, p_value = stats.ks_2samp(observed_delays, simulated_delays)

    return {
        'ks_statistic': ks_stat,
        'p_value': p_value,
        'interpretation': (
            f"KS statistic = {ks_stat:.4f}, p = {p_value:.4f}. "
            f"The simulated delay distribution is "
            f"{'consistent with' if p_value > 0.05 else 'significantly different from'} "
            "the observed distribution at alpha=0.05. "
            "Note: non-rejection is necessary but not sufficient for model validity."
        ),
    }

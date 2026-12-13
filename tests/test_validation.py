"""Tests for validation and assumption checking correctness."""
import pytest
import numpy as np
from ctmc_network.validation.ph_test import proportional_hazards_test
from ctmc_network.validation.cascade_validation import (
    validate_cascade_frequency,
    ks_test_cascade_delays,
)


def test_ph_test_recounts_gamma_zero():
    """PH test should not reject constant rate (gamma=0) on large mock data."""
    rng = np.random.default_rng(42)
    rate = 0.05
    n_events = 50
    times = np.sort(rng.exponential(1.0 / rate, size=n_events).cumsum())
    counts = np.arange(1, n_events + 1)
    
    # Run proportional hazards test
    res = proportional_hazards_test(
        event_times_affected=times,
        event_counts_affected=counts,
        exposure_baseline=1000.0,
        n_baseline=50,
        alpha=0.05,
    )
    
    assert res['ph_holds'] is True or res['p_value'] > 0.01, f"P-value: {res['p_value']}"


def test_cascade_frequency_validation():
    """Frequency validation should correctly calculate ratios and pass status."""
    obs = [{'delay': 1.0}, {'delay': 2.0}]
    sim = [{'delay': 1.1}, {'delay': 1.8}, {'delay': 2.5}]
    
    res = validate_cascade_frequency(obs, sim, T_obs=100.0, T_sim=150.0)
    assert res['passes'] is True
    assert abs(res['frequency_ratio'] - 1.0) < 1e-7


def test_ks_test_delays():
    """KS test should compare two distributions and return valid p-value."""
    rng = np.random.default_rng(42)
    obs_delays = rng.exponential(1.0, size=20)
    sim_delays = rng.exponential(1.0, size=25)
    
    res = ks_test_cascade_delays(obs_delays, sim_delays)
    assert 0.0 <= res['ks_statistic'] <= 1.0
    assert 0.0 <= res['p_value'] <= 1.0

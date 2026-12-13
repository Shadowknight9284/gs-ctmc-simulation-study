"""
Diagnostic computations for GS-CTMC simulation studies.

Computes per-replication and aggregated diagnostics from simulation
trajectories, including availability, transition counts, sojourn time
analysis, pseudo-absorbing state detection, and mixing diagnostics.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from scipy import stats


def compute_replication_diagnostics(
    trajectory,
    component_ids: List[str],
    working_states: Optional[Dict[str, set]] = None,
) -> dict:
    """
    Compute diagnostics for a single simulation replication.

    Parameters
    ----------
    trajectory : Trajectory
        A completed simulation trajectory.
    component_ids : list of str
        Ordered component IDs.
    working_states : dict mapping component_id to set of working states, optional
        Defaults to {0} for all components.

    Returns
    -------
    dict with keys:
        'component_availability' : dict {str: float}
        'system_availability' : float
        'transition_count' : int
        'event_rate' : float
        'max_sojourn_time' : dict {str: float}
        'pseudo_absorbing_flag' : bool
        'mixing_diagnostic' : float
        'sojourn_ks_pvalue' : float or None
    """
    if working_states is None:
        working_states = {cid: {0} for cid in component_ids}

    # Component and system availability
    comp_avail = {
        cid: trajectory.component_availability(cid, working_states.get(cid, {0}))
        for cid in component_ids
    }
    sys_avail = trajectory.system_availability(working_states)

    # Transition count (exclude initial event)
    n_transitions = len(trajectory.events) - 1

    # Event rate (transitions per unit time in the statistics window)
    stats_duration = trajectory.T_max - trajectory.warmup
    # Count transitions in the statistics window only
    n_post_warmup = sum(
        1 for ev in trajectory.events
        if ev.component is not None and ev.time >= trajectory.warmup
    )
    event_rate = n_post_warmup / stats_duration if stats_duration > 0 else 0.0

    # Max sojourn time per component (post-warmup)
    max_sojourn = _compute_max_sojourn(trajectory, component_ids)

    # Pseudo-absorbing flag: any component spends > 10% of T_max in a single sojourn
    threshold = 0.10 * trajectory.T_max
    pseudo_absorbing = any(
        sojourn > threshold for sojourn in max_sojourn.values()
    )

    # Mixing diagnostic: |availability_first_half - availability_second_half|
    mixing_diag = _compute_mixing_diagnostic(trajectory, component_ids, working_states)

    # Sojourn KS test (optional, may return None if insufficient data)
    ks_pvalue = _compute_sojourn_ks_test(trajectory, component_ids)

    return {
        'component_availability': comp_avail,
        'system_availability': sys_avail,
        'transition_count': n_transitions,
        'event_rate': event_rate,
        'max_sojourn_time': max_sojourn,
        'pseudo_absorbing_flag': pseudo_absorbing,
        'mixing_diagnostic': mixing_diag,
        'sojourn_ks_pvalue': ks_pvalue,
    }


def aggregate_diagnostics(
    replication_results: List[dict],
    component_ids: List[str],
) -> dict:
    """
    Aggregate diagnostics across multiple replications.

    Parameters
    ----------
    replication_results : list of dict
        Per-replication diagnostic dicts from compute_replication_diagnostics.
    component_ids : list of str
        Ordered component IDs.

    Returns
    -------
    dict with keys:
        'system_availability_mean' : float
        'system_availability_std' : float
        'system_availability_ci95' : (float, float)
        'component_availability_mean' : dict {str: float}
        'component_availability_std' : dict {str: float}
        'transition_count_mean' : float
        'event_rate_mean' : float
        'pseudo_absorbing_fraction' : float
        'mixing_diagnostic_mean' : float
        'max_sojourn_time_mean' : dict {str: float}
        'sojourn_ks_pvalue_mean' : float or None
    """
    n_reps = len(replication_results)
    if n_reps == 0:
        return {}

    # System availability
    sys_avails = np.array([r['system_availability'] for r in replication_results])
    sys_mean = float(np.mean(sys_avails))
    sys_std = float(np.std(sys_avails, ddof=1)) if n_reps > 1 else 0.0
    sys_se = sys_std / np.sqrt(n_reps) if n_reps > 1 else 0.0
    sys_ci = (sys_mean - 1.96 * sys_se, sys_mean + 1.96 * sys_se)

    # Component availability
    comp_avail_mean = {}
    comp_avail_std = {}
    for cid in component_ids:
        vals = np.array([r['component_availability'][cid] for r in replication_results])
        comp_avail_mean[cid] = float(np.mean(vals))
        comp_avail_std[cid] = float(np.std(vals, ddof=1)) if n_reps > 1 else 0.0

    # Transition counts
    trans_counts = np.array([r['transition_count'] for r in replication_results])
    trans_mean = float(np.mean(trans_counts))

    # Event rates
    event_rates = np.array([r['event_rate'] for r in replication_results])
    event_rate_mean = float(np.mean(event_rates))

    # Pseudo-absorbing fraction
    n_pseudo = sum(1 for r in replication_results if r['pseudo_absorbing_flag'])
    pseudo_frac = n_pseudo / n_reps

    # Mixing diagnostic
    mixing_vals = np.array([r['mixing_diagnostic'] for r in replication_results])
    mixing_mean = float(np.mean(mixing_vals))

    # Max sojourn
    max_sojourn_mean = {}
    for cid in component_ids:
        vals = np.array([r['max_sojourn_time'][cid] for r in replication_results])
        max_sojourn_mean[cid] = float(np.mean(vals))

    # KS p-values (may be None)
    ks_vals = [r['sojourn_ks_pvalue'] for r in replication_results if r['sojourn_ks_pvalue'] is not None]
    ks_mean = float(np.mean(ks_vals)) if ks_vals else None

    return {
        'system_availability_mean': sys_mean,
        'system_availability_std': sys_std,
        'system_availability_ci95': sys_ci,
        'component_availability_mean': comp_avail_mean,
        'component_availability_std': comp_avail_std,
        'transition_count_mean': trans_mean,
        'event_rate_mean': event_rate_mean,
        'pseudo_absorbing_fraction': pseudo_frac,
        'mixing_diagnostic_mean': mixing_mean,
        'max_sojourn_time_mean': max_sojourn_mean,
        'sojourn_ks_pvalue_mean': ks_mean,
    }


def _compute_max_sojourn(
    trajectory,
    component_ids: List[str],
) -> Dict[str, float]:
    """
    Compute the maximum sojourn time per component in the post-warmup window.
    """
    max_sojourn = {cid: 0.0 for cid in component_ids}
    warmup = trajectory.warmup
    T_max = trajectory.T_max

    for cid in component_ids:
        # Track entry time for current state
        prev_time = 0.0
        for ev in trajectory.events:
            if ev.component == cid:
                # Sojourn from prev_time to ev.time
                sojourn = ev.time - prev_time
                # Only count if at least partially in post-warmup window
                effective_start = max(prev_time, warmup)
                effective_end = min(ev.time, T_max)
                if effective_end > effective_start:
                    effective_sojourn = effective_end - effective_start
                    max_sojourn[cid] = max(max_sojourn[cid], effective_sojourn)
                prev_time = ev.time

        # Final sojourn from last event to T_max
        effective_start = max(prev_time, warmup)
        if T_max > effective_start:
            final_sojourn = T_max - effective_start
            max_sojourn[cid] = max(max_sojourn[cid], final_sojourn)

    return max_sojourn


def _compute_mixing_diagnostic(
    trajectory,
    component_ids: List[str],
    working_states: Dict[str, set],
) -> float:
    """
    Compare system availability in first half vs second half of post-warmup window.

    Returns absolute difference. Small values indicate good mixing.
    """
    warmup = trajectory.warmup
    T_max = trajectory.T_max
    midpoint = warmup + (T_max - warmup) / 2.0

    # Compute availability in each half by creating sub-views
    # First half: [warmup, midpoint]
    # Second half: [midpoint, T_max]
    first_half_avails = []
    second_half_avails = []

    for cid in component_ids:
        ws = working_states.get(cid, {0})

        # First half availability
        first_avail = _availability_in_window(
            trajectory, cid, warmup, midpoint, ws
        )
        # Second half availability
        second_avail = _availability_in_window(
            trajectory, cid, midpoint, T_max, ws
        )
        first_half_avails.append(first_avail)
        second_half_avails.append(second_avail)

    # System availability = product (series structure)
    sys_first = float(np.prod(first_half_avails))
    sys_second = float(np.prod(second_half_avails))

    return abs(sys_first - sys_second)


def _availability_in_window(
    trajectory,
    component_id: str,
    t_start: float,
    t_end: float,
    working_states: set,
) -> float:
    """
    Compute time-average availability for one component in [t_start, t_end].
    """
    duration = t_end - t_start
    if duration <= 0:
        return 0.0

    # Determine state at t_start
    prev_state = trajectory.events[0].states[component_id]
    for event in trajectory.events:
        if event.time > t_start:
            break
        if event.component == component_id:
            prev_state = event.to_state

    prev_t = t_start
    time_working = 0.0

    for event in trajectory.events:
        if event.time <= t_start:
            continue
        if event.time > t_end:
            break
        if event.component == component_id:
            if prev_state in working_states:
                time_working += event.time - prev_t
            prev_t = event.time
            prev_state = event.to_state

    # Final interval
    if prev_state in working_states:
        time_working += t_end - prev_t

    return time_working / duration


def _compute_sojourn_ks_test(
    trajectory,
    component_ids: List[str],
) -> Optional[float]:
    """
    KS test of working-state sojourn times vs exponential distribution.

    Tests the first component's working-state sojourns. Returns p-value,
    or None if insufficient data (< 10 sojourns).
    """
    if not component_ids:
        return None

    # Use the first component for the test
    cid = component_ids[0]
    warmup = trajectory.warmup

    # Collect working-state sojourn times in post-warmup window
    sojourns = []
    in_working = False
    entry_time = None

    # Determine initial state at warmup
    state = trajectory.events[0].states[cid]
    for ev in trajectory.events:
        if ev.time > warmup:
            break
        if ev.component == cid:
            state = ev.to_state

    if state == 0:  # working
        in_working = True
        entry_time = warmup

    for ev in trajectory.events:
        if ev.time <= warmup:
            continue
        if ev.time > trajectory.T_max:
            break
        if ev.component == cid:
            if ev.from_state == 0 and ev.to_state != 0:
                # Exiting working state
                if in_working and entry_time is not None:
                    sojourns.append(ev.time - entry_time)
                in_working = False
                entry_time = None
            elif ev.from_state != 0 and ev.to_state == 0:
                # Entering working state
                in_working = True
                entry_time = ev.time

    if len(sojourns) < 10:
        return None

    # Fit exponential and run KS test
    mean_sojourn = np.mean(sojourns)
    rate = 1.0 / mean_sojourn
    ks_stat, p_value = stats.kstest(sojourns, 'expon', args=(0, 1.0 / rate))

    return float(p_value)

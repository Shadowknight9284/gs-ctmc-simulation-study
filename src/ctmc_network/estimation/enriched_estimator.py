"""
Enriched (previous-state-stratified) coupling estimation.

Every other estimator in this package (theta_estimator.py's
single-/multi-parent MLE, joint_path_mle.py's numerical fit) conditions
the parent's activation `a` on its *current* state only:
`a = 1 if states[p] in trigger_states else 0` (see
data_prep.compute_exposures_and_counts). That is exactly the
representational restriction of a standard continuous-time Bayesian
network conditional intensity matrix (CIM) - see paper Section on
Continuous-Time Bayesian Networks. It is a real restriction: the
Network/get_effective_rate model this package simulates from supports a
strictly richer 5D coupling tensor, indexed additionally by the parent's
*previous* state and the target's state at the parent's last transition
(core/network.py:get_effective_rate). Nothing in estimation/ before this
module fit that richer tensor from data - every estimator here silently
matched only the current-state-only special case.

This module fits theta as a function of each of the two additional
enrichment axes in turn, by stratifying exposures/counts and running the
existing closed-form single-parent MLE independently within each
stratum:

- `compute_exposures_and_counts_by_prev_state` / `estimate_theta_by_previous_state`
  stratify on the SOURCE's previous state (src_prev).
- `compute_exposures_and_counts_by_tgt_at_event` / `estimate_theta_by_tgt_at_event`
  stratify on the TARGET's own state at the moment the source last
  transitioned (tgt_at_event, i.e. `s_{j|i}^{at_event}` in the paper).

This is what lets the paper's representational novelty claim ("not
expressible as a standard CIM") be demonstrated empirically rather than
argued only in the abstract: see
simulation_studies/run_study_ctbn_ablation.py (src_prev axis) and
simulation_studies/run_study_ctbn_ablation_axis2.py (tgt_at_event axis),
which each compare this module's per-stratum fits against the collapsed
(CTBN-equivalent) estimate from estimate_theta_single_parent on the same
data.
"""

from typing import Dict, List, Optional, Tuple

from ctmc_network.core.network import Network
from ctmc_network.simulation.trajectory import Trajectory
from ctmc_network.estimation.theta_estimator import estimate_theta_single_parent


def compute_exposures_and_counts_by_prev_state(
    network: Network,
    trajectories: List[Trajectory],
    source_id: str,
    target_id: str,
) -> Tuple[Dict[Tuple[int, Optional[int], int], float], Dict[Tuple[int, int, Optional[int], int], int]]:
    """
    Single-edge exposures/counts, stratified by the source's previous
    physical state at each interval, in addition to the usual
    current-state activation indicator.

    Unlike data_prep.compute_exposures_and_counts (which is multi-parent
    and returns per-component dicts keyed only by (k, activation_tuple)),
    this is deliberately restricted to one (source_id, target_id) edge so
    the stratifying axis (source's previous state) is unambiguous.

    Parameters
    ----------
    network : Network
    trajectories : list of Trajectory
    source_id, target_id : str
        The single edge to stratify. Must already exist in network.edges.

    Returns
    -------
    exposures : dict { (k, src_prev, a): float }
        Total time target spent in state k, while source's previous
        state was src_prev and source's current-state activation
        indicator was a (1 if source's current state is in its
        trigger_states, else 0).
    counts : dict { (k, l, src_prev, a): int }
        Observed k -> l transition counts under the same stratification.

    Notes
    -----
    Intervals before the source's first recorded transition have
    src_prev = None (no previous state is defined yet) and are pooled
    under that key rather than discarded, so exposure is not silently
    lost - but None strata are not meaningful for comparing "which prior
    state led here" and should usually be excluded by the caller when
    fitting (see estimate_theta_by_previous_state).
    """
    if (source_id, target_id) not in network.edges:
        raise ValueError(f"No edge ({source_id!r} -> {target_id!r}) in network.")
    src_comp = network.components[source_id]

    exposures: Dict[Tuple[int, Optional[int], int], float] = {}
    counts: Dict[Tuple[int, int, Optional[int], int], int] = {}

    for traj in trajectories:
        events = traj.events
        n_events = len(events)
        if n_events == 0:
            continue

        for i in range(n_events):
            t_curr = events[i].time
            t_next = events[i + 1].time if i < n_events - 1 else traj.T_max
            dt = t_next - t_curr
            if dt <= 0:
                continue

            states = events[i].states
            k = states[target_id]
            src_curr = states[source_id]
            a = 1 if src_curr in src_comp.trigger_states else 0

            prev_states = events[i].previous_states
            src_prev = prev_states.get(source_id) if prev_states is not None else None

            key = (k, src_prev, a)
            exposures[key] = exposures.get(key, 0.0) + dt

            if i < n_events - 1:
                next_ev = events[i + 1]
                if next_ev.component == target_id:
                    l = next_ev.to_state
                    count_key = (k, l, src_prev, a)
                    counts[count_key] = counts.get(count_key, 0) + 1

    return exposures, counts


def estimate_theta_by_previous_state(
    exposures: Dict[Tuple[int, Optional[int], int], float],
    counts: Dict[Tuple[int, int, Optional[int], int], int],
    k: int,
    l: int,
    src_prev_values: List[int],
) -> Dict[int, Tuple[float, float]]:
    """
    Fit a separate closed-form single-parent theta for each value of the
    source's previous state, using only that stratum's data.

    Parameters
    ----------
    exposures, counts : dict
        Output of compute_exposures_and_counts_by_prev_state.
    k, l : int
        Target transition to fit (e.g. 0 -> 1, working -> failed).
    src_prev_values : list of int
        Which previous-state strata to fit (e.g. [0, 1]). A stratum with
        zero exposure or complete separation raises ValueError from
        estimate_theta_single_parent, same as the collapsed estimator -
        propagated to the caller rather than silently skipped, since a
        missing stratum is exactly the kind of identifiability failure
        Proposition 4 already requires callers to handle explicitly.

    Returns
    -------
    dict { src_prev_value: (theta_hat, se) }
    """
    results: Dict[int, Tuple[float, float]] = {}
    for src_prev in src_prev_values:
        T_0 = exposures.get((k, src_prev, 0), 0.0)
        T_1 = exposures.get((k, src_prev, 1), 0.0)
        n_0 = counts.get((k, l, src_prev, 0), 0)
        n_1 = counts.get((k, l, src_prev, 1), 0)
        theta_hat, se = estimate_theta_single_parent(n_0, T_0, n_1, T_1, k, l)
        results[src_prev] = (theta_hat, se)
    return results


def compute_exposures_and_counts_by_tgt_at_event(
    network: Network,
    trajectories: List[Trajectory],
    source_id: str,
    target_id: str,
) -> Tuple[Dict[Tuple[int, Optional[int], int], float], Dict[Tuple[int, int, Optional[int], int], int]]:
    """
    Single-edge exposures/counts, stratified by the TARGET's own state at
    the moment of the SOURCE's most recent transition (the
    `states_at_last_parent_transition` enrichment axis - `s_{j|i}^{at_event}`
    in the paper), in addition to the usual current-state activation
    indicator. The counterpart to compute_exposures_and_counts_by_prev_state,
    which stratifies on the source's previous state instead.

    Parameters
    ----------
    network : Network
    trajectories : list of Trajectory
    source_id, target_id : str
        The single edge to stratify. Must already exist in network.edges.

    Returns
    -------
    exposures : dict { (k, tgt_at_event, a): float }
        Total time target spent in state k, while its own state at the
        source's last transition was tgt_at_event and the source's
        current-state activation indicator was a.
    counts : dict { (k, l, tgt_at_event, a): int }
        Observed k -> l transition counts under the same stratification.

    Notes
    -----
    `tgt_at_event` defaults to the target's initial state until the
    source's first transition (see Network.get_effective_rate /
    Component.state_at_last_parent_transition); it is never None here,
    unlike src_prev in compute_exposures_and_counts_by_prev_state, since
    the target always has *some* state at t=0.
    """
    if (source_id, target_id) not in network.edges:
        raise ValueError(f"No edge ({source_id!r} -> {target_id!r}) in network.")
    src_comp = network.components[source_id]

    exposures: Dict[Tuple[int, Optional[int], int], float] = {}
    counts: Dict[Tuple[int, int, Optional[int], int], int] = {}

    for traj in trajectories:
        events = traj.events
        n_events = len(events)
        if n_events == 0:
            continue

        for i in range(n_events):
            t_curr = events[i].time
            t_next = events[i + 1].time if i < n_events - 1 else traj.T_max
            dt = t_next - t_curr
            if dt <= 0:
                continue

            states = events[i].states
            k = states[target_id]
            src_curr = states[source_id]
            a = 1 if src_curr in src_comp.trigger_states else 0

            tgt_at_event_map = events[i].states_at_last_parent_transition
            tgt_at_event = tgt_at_event_map.get((source_id, target_id)) if tgt_at_event_map is not None else None

            key = (k, tgt_at_event, a)
            exposures[key] = exposures.get(key, 0.0) + dt

            if i < n_events - 1:
                next_ev = events[i + 1]
                if next_ev.component == target_id:
                    l = next_ev.to_state
                    count_key = (k, l, tgt_at_event, a)
                    counts[count_key] = counts.get(count_key, 0) + 1

    return exposures, counts


def estimate_theta_by_tgt_at_event(
    exposures: Dict[Tuple[int, Optional[int], int], float],
    counts: Dict[Tuple[int, int, Optional[int], int], int],
    k: int,
    l: int,
    tgt_at_event_values: List[int],
) -> Dict[int, Tuple[float, float]]:
    """
    Fit a separate closed-form single-parent theta for each value of the
    target's own state at the source's last transition, using only that
    stratum's data. The counterpart to estimate_theta_by_previous_state.

    Parameters
    ----------
    exposures, counts : dict
        Output of compute_exposures_and_counts_by_tgt_at_event.
    k, l : int
        Target transition to fit.
    tgt_at_event_values : list of int
        Which tgt_at_event strata to fit (e.g. [0, 1]). A stratum with
        zero exposure or complete separation raises ValueError from
        estimate_theta_single_parent, same as the collapsed estimator.

    Returns
    -------
    dict { tgt_at_event_value: (theta_hat, se) }
    """
    results: Dict[int, Tuple[float, float]] = {}
    for tgt_at_event in tgt_at_event_values:
        T_0 = exposures.get((k, tgt_at_event, 0), 0.0)
        T_1 = exposures.get((k, tgt_at_event, 1), 0.0)
        n_0 = counts.get((k, l, tgt_at_event, 0), 0)
        n_1 = counts.get((k, l, tgt_at_event, 1), 0)
        theta_hat, se = estimate_theta_single_parent(n_0, T_0, n_1, T_1, k, l)
        results[tgt_at_event] = (theta_hat, se)
    return results

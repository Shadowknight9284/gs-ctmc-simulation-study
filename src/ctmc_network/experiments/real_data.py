"""
Loader and fitter utilities for real/observed reliability dataset logs.

Bridges the flat, per-component CSV schema documented in
load_reliability_events() into the Network/Trajectory objects the rest
of the package (estimation.data_prep, estimation.theta_estimator,
simulation.gillespie) already understands, so real event logs can be
fed through the same estimation pipeline that simulated data uses,
unmodified.
"""

from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from pathlib import Path


def load_reliability_events(csv_path: str) -> pd.DataFrame:
    """
    Load reliability event log from CSV.
    Expected columns: [timestamp, component_id, state_before, state_after, duration_seconds]

    `timestamp` must be numeric and already in the time unit your Q/theta
    parameters are calibrated in (e.g. days) - if your source data uses
    datetimes, convert to a numeric axis (e.g. seconds or days since a
    reference epoch) before passing the DataFrame to the functions below.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Event log not found at: {csv_path}")
    df = pd.read_csv(path)
    return df


def trajectory_to_event_log(trajectory) -> pd.DataFrame:
    """
    Convert a Trajectory (e.g. from simulate_gillespie) into the flat
    event-log schema documented in load_reliability_events(). Inverse of
    reconstruct_enriched_trajectory - lets simulated data round-trip
    through the same ingestion path real logs use, and lets simulated
    data be exported/shared in the documented CSV format.

    `duration_seconds` is populated as the time since that *same*
    component's previous transition (or since t=0 for its first) -
    estimate_Q_from_events/estimate_Q_mle read this column directly
    rather than deriving it from timestamps, so it must be a real,
    correct per-component sojourn duration, not a placeholder.
    """
    rows = []
    last_time_per_component = {cid: 0.0 for cid in trajectory.component_ids}
    for ev in trajectory.events:
        if ev.component is None:
            continue  # skip the synthetic t=0 initial-state event
        duration = ev.time - last_time_per_component[ev.component]
        rows.append({
            "timestamp": ev.time,
            "component_id": ev.component,
            "state_before": ev.from_state,
            "state_after": ev.to_state,
            "duration_seconds": duration,
        })
        last_time_per_component[ev.component] = ev.time
    return pd.DataFrame(rows)


def estimate_Q_from_events(
    event_df: pd.DataFrame,
    component_id: str,
    n_states: int,
    component_col: str = "component_id",
    state_col: str = "state_before",
    next_state_col: str = "state_after",
    duration_col: str = "duration_seconds",
):
    """
    Thin wrapper around estimation.q_estimator.estimate_Q_mle that slices
    a flat multi-component event log down to one component's rows first.
    No new estimation math - reuses the existing, tested MLE.

    Raises
    ------
    ValueError
        If no rows for `component_id` exist in `event_df`.
    """
    from ctmc_network.estimation.q_estimator import estimate_Q_mle

    comp_df = event_df[event_df[component_col] == component_id]
    if comp_df.empty:
        raise ValueError(f"No events found for component_id={component_id!r} in event log.")
    return estimate_Q_mle(
        comp_df, n_states,
        state_col=state_col, next_state_col=next_state_col, duration_col=duration_col,
    )


def infer_network_topology(
    event_df: pd.DataFrame,
    edges: Iterable[Tuple[str, str]],
    n_states: Optional[int] = None,
    trigger_states: Optional[Dict[str, Set[int]]] = None,
    component_col: str = "component_id",
    state_col: str = "state_before",
    next_state_col: str = "state_after",
    duration_col: str = "duration_seconds",
):
    """
    Build a Network from a raw multi-component event log plus a
    user-supplied dependency edge list.

    Each component's baseline Q is estimated directly from its observed
    transitions via estimate_Q_from_events (MLE). Dependency *topology*
    (which components influence which) cannot be inferred from the data
    here - `edges` must come from domain knowledge; this is the same
    "learned graph structure" gap the paper lists as future work
    (Section 8.4), not something this function attempts to solve.

    Returned edges carry a placeholder theta=0 (no assumed coupling
    effect) - fit the real theta afterward via
    reconstruct_enriched_trajectory + estimation.data_prep +
    estimation.theta_estimator, the same pipeline used for simulated data.

    Parameters
    ----------
    n_states : int, optional
        If given, used as the state-space size for every component.
        Otherwise inferred per-component as
        max(state_before, state_after) + 1 observed in that component's
        rows.
    trigger_states : dict {str: set of int}, optional
        Per-component trigger states. Defaults to {n_states - 1}
        (the highest-indexed state) for each component if not given.

    Returns
    -------
    Network
        Ready for reconstruct_enriched_trajectory() and simulate_gillespie()
        once theta has been fit.
    """
    from ctmc_network.core.component import Component
    from ctmc_network.core.network import Network

    component_ids = sorted(event_df[component_col].unique())
    net = Network()
    for cid in component_ids:
        comp_df = event_df[event_df[component_col] == cid]
        inferred_n_states = n_states or (
            int(max(comp_df[state_col].max(), comp_df[next_state_col].max())) + 1
        )
        Q_hat, _, _ = estimate_Q_from_events(
            event_df, cid, inferred_n_states,
            component_col=component_col, state_col=state_col,
            next_state_col=next_state_col, duration_col=duration_col,
        )
        ts = (trigger_states or {}).get(cid, {inferred_n_states - 1})
        net.add_component(Component(cid, Q_hat, trigger_states=ts))

    for src, tgt in edges:
        m_tgt = net.components[tgt].n_states
        net.add_dependency(src, tgt, np.zeros((m_tgt, m_tgt)))

    return net


def reconstruct_enriched_trajectory(
    event_df: pd.DataFrame,
    network,
    timestamp_col: str = "timestamp",
    component_col: str = "component_id",
    state_col: str = "state_before",
    next_state_col: str = "state_after",
    T_max: Optional[float] = None,
):
    """
    Merge a flat, multi-component event log into a single time-ordered
    Trajectory - the same object simulate_gillespie() produces - so the
    existing estimation pipeline (data_prep.compute_exposures_and_counts,
    theta_estimator, and anything built on Network.get_effective_rate)
    runs unmodified on real data.

    Parameters
    ----------
    T_max : float, optional
        The true end of the observation window. Defaults to the last
        observed event's timestamp, which understates true exposure
        whenever observation continued past the last recorded transition
        (the normal case for real logs) - pass the actual window end
        (e.g. "when the log was pulled") if you know it, so the final
        state's exposure duration is counted correctly.

    Reconstructs the full enriched bookkeeping (previous_states,
    states_at_last_parent_transition) the same way simulate_gillespie
    does it live, not just the plain joint state - so the result is
    usable by both the current theta estimators (which only need
    `states`/`component`/`from_state`/`to_state`) and anything using the
    5D-tensor enriched semantics directly (e.g. a future joint
    path-likelihood estimator over Network.get_effective_rate).

    Assumptions
    -----------
    - Every component in `network` must have at least one row in
      `event_df`. Each component's *first* observed `state_col` value is
      treated as its state at t=0 (the start of the observation window) -
      if your log doesn't actually start there, this will misrepresent
      the initial state.
    - `timestamp_col` values are treated as elapsed time since t=0
      (the same convention Trajectory.events already uses) - they are
      used as-is, not shifted or re-anchored to the first observed row.
      If your first transition happens at timestamp=10.1, the
      reconstructed Trajectory correctly has 10.1 time units of exposure
      in the initial state before that transition; it does not treat
      10.1 as a new time origin.
    - `timestamp_col` must be numeric and monotonically sortable; this
      function does not parse datetimes.
    - The log must be internally consistent: a row's `state_col` must
      match the previously recorded state for that component (checked,
      raises ValueError on mismatch rather than silently producing wrong
      exposure/count statistics downstream).

    Raises
    ------
    ValueError
        If `event_df` is empty, a network component has no matching rows,
        or the log is internally inconsistent (a row's `state_before`
        doesn't match the component's previously tracked state).
    """
    from ctmc_network.simulation.trajectory import Trajectory, Event

    if event_df.empty:
        raise ValueError("event_df is empty; nothing to reconstruct.")

    missing = set(network.components) - set(event_df[component_col].unique())
    if missing:
        raise ValueError(f"No events found for network components: {sorted(missing)}")

    sorted_df = event_df.sort_values(timestamp_col, kind="stable")

    current_states: Dict[str, int] = {}
    for cid in network.components:
        first_row = sorted_df[sorted_df[component_col] == cid].iloc[0]
        current_states[cid] = int(first_row[state_col])

    previous_states: Dict[str, Optional[int]] = {cid: None for cid in network.components}
    states_at_last_parent_transition: Dict[Tuple[str, str], int] = {}
    for cid in network.components:
        for src_id in network.parents[cid]:
            states_at_last_parent_transition[(src_id, cid)] = current_states[cid]

    events: List[Event] = [Event(
        time=0.0,
        states=dict(current_states),
        component=None,
        from_state=None,
        to_state=None,
        previous_states=dict(previous_states),
        states_at_last_parent_transition=dict(states_at_last_parent_transition),
    )]

    for _, row in sorted_df.iterrows():
        cid = row[component_col]
        if cid not in network.components:
            continue  # event for a component outside this network; ignore

        t = float(row[timestamp_col])
        from_state = int(row[state_col])
        to_state = int(row[next_state_col])

        if current_states[cid] != from_state:
            raise ValueError(
                f"Event log inconsistency for {cid!r} at t={t}: expected current "
                f"state {current_states[cid]}, row says state_before={from_state}."
            )

        previous_states[cid] = from_state
        current_states[cid] = to_state

        for child_id in network.children[cid]:
            states_at_last_parent_transition[(cid, child_id)] = current_states[child_id]

        events.append(Event(
            time=t,
            states=dict(current_states),
            component=cid,
            from_state=from_state,
            to_state=to_state,
            previous_states=dict(previous_states),
            states_at_last_parent_transition=dict(states_at_last_parent_transition),
        ))

    resolved_T_max = T_max if T_max is not None else events[-1].time
    if resolved_T_max < events[-1].time:
        raise ValueError(
            f"T_max={resolved_T_max} is before the last observed event at "
            f"t={events[-1].time}; T_max must cover the full observation window."
        )
    return Trajectory(
        events=events, T_max=resolved_T_max, warmup=0.0,
        component_ids=list(network.components.keys()),
    )

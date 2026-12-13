"""
Trajectory: storage class for a single simulation run.

A Trajectory stores the sequence of Events and provides methods to:
  - Compute component availability (time-average fraction in state 0)
    over [warmup, T_max] only — excluding transient warm-up period.
  - Detect cascade events (model edges only)
  - Export to pandas DataFrame
  - Compute system availability
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple


@dataclass
class Event:
    """A single state-transition event."""
    time: float
    states: Dict[str, int]                                           # Full system state AFTER this event
    component: Optional[str]                                         # Which component transitioned (None = initial)
    from_state: Optional[int]                                        # State before transition
    to_state: Optional[int]                                          # State after transition
    previous_states: Optional[Dict[str, Optional[int]]] = None      # Enriched previous physical states of components
    states_at_last_parent_transition: Optional[Dict[Tuple[str, str], int]] = None  # target state at parent transition event, keyed by (parent_id, target_id)


@dataclass
class Trajectory:
    """
    A complete simulated trajectory.

    Parameters
    ----------
    events : list of Event
        Chronologically ordered events. First event is always the
        initial state at t=0.
    T_max : float
        Simulation horizon.
    warmup : float
        Warm-up period in time units. Availability statistics are
        accumulated only over [warmup, T_max]. Must satisfy 0 <= warmup < T_max.
        Default 0.0 (no warm-up; statistics cover full [0, T_max]).
    component_ids : list of str
        Ordered list of component IDs.
    """
    events: List[Event]
    T_max: float
    component_ids: List[str]
    warmup: float = 0.0

    def _state_at(self, t: float, component_id: str) -> int:
        """
        Return state of component_id at time t by scanning events up to t.
        Used to determine the initial state of a component at t=warmup.
        """
        state = self.events[0].states[component_id]  # state at t=0
        for event in self.events:
            if event.time > t:
                break
            if event.component == component_id:
                state = event.to_state
        return state

    def to_dataframe(self):
        """Convert to a tidy DataFrame with one row per event."""
        import pandas as pd
        rows = []
        for ev in self.events:
            row = {
                'time': ev.time,
                'component': ev.component,
                'from_state': ev.from_state,
                'to_state': ev.to_state,
            }
            row.update({f'state_{cid}': ev.states[cid] for cid in self.component_ids})
            rows.append(row)
        return pd.DataFrame(rows)

    def component_availability(self, component_id: str,
                                working_states: Optional[set] = None) -> float:
        """
        Compute time-average availability for one component over [warmup, T_max].

        CHANGED from original: statistics are accumulated over [warmup, T_max]
        rather than [0, T_max], eliminating transient bias from non-stationary
        starting state.

        Parameters
        ----------
        component_id : str
        working_states : set of int, optional
            States counted as "working". Defaults to {0}.

        Returns
        -------
        float
            Fraction of [warmup, T_max] spent in working_states.
        """
        if working_states is None:
            working_states = {0}

        t_start = self.warmup
        duration = self.T_max - self.warmup

        # Determine state at t=warmup by scanning events up to warmup
        prev_t = t_start
        prev_state = self._state_at(t_start, component_id)

        time_working = 0.0

        for event in self.events:
            if event.time <= t_start:
                continue
            if event.time > self.T_max:
                break
            if event.component == component_id:
                if prev_state in working_states:
                    time_working += event.time - prev_t
                prev_t = event.time
                prev_state = event.to_state

        # Account for time after last relevant event until T_max
        if prev_state in working_states:
            time_working += self.T_max - prev_t

        return time_working / duration

    def system_availability(self, working_states_per_comp: Optional[Dict[str, set]] = None) -> float:
        """
        Compute system availability = fraction of [warmup, T_max] ALL components working.

        Parameters
        ----------
        working_states_per_comp : dict {str: set}, optional
            Per-component working states. Defaults to {0} for all.

        Returns
        -------
        float
        """
        if working_states_per_comp is None:
            working_states_per_comp = {cid: {0} for cid in self.component_ids}

        t_start = self.warmup
        duration = self.T_max - self.warmup

        # Collect events in [warmup, T_max]; need state at t_start
        # Build list of (time, states_snapshot) starting from warmup
        checkpoints = []
        # State snapshot at warmup
        state_at_warmup = {cid: self._state_at(t_start, cid) for cid in self.component_ids}
        checkpoints.append((t_start, state_at_warmup))

        for ev in self.events:
            if ev.time <= t_start:
                continue
            if ev.time > self.T_max:
                break
            checkpoints.append((ev.time, ev.states))

        total_system_working = 0.0
        for i in range(len(checkpoints) - 1):
            t_a, states_a = checkpoints[i]
            t_b, _ = checkpoints[i + 1]
            dt = t_b - t_a
            if all(states_a[cid] in working_states_per_comp[cid] for cid in self.component_ids):
                total_system_working += dt

        # Final interval: last checkpoint to T_max
        t_last, states_last = checkpoints[-1]
        dt_final = self.T_max - t_last
        if all(states_last[cid] in working_states_per_comp[cid] for cid in self.component_ids):
            total_system_working += dt_final

        return total_system_working / duration

    def detect_cascades(self, trigger_states: Dict[str, set],
                         valid_edges: Optional[frozenset] = None,
                         time_window: float = 1.0) -> List[dict]:
        """
        Detect cascade events over [warmup, T_max].

        A cascade event for edge (src, tgt) is defined as:
          - src enters a trigger state at time t (within [warmup, T_max])
          - tgt transitions to a HIGHER state within (t, t + time_window]
          - tgt was NOT already in that higher state at time t

        Parameters
        ----------
        trigger_states : dict {str: set}
            For each component, the states that count as "trigger" (e.g., failure).
        valid_edges : frozenset of (str, str), optional
            If provided, only evaluate cascades for these (source, target) pairs.
            Restricts output to model edges only (prevents correlation/causation
            conflation). Strongly recommended.
        time_window : float
            Detection window in time units. Default 1.0 day.

        Returns
        -------
        list of dict with keys:
            source_id, source_time, source_from, source_to,
            target_id, target_time, target_from, target_to, delay
        """
        cascades = []

        # Filter trigger events to [warmup, T_max]
        trigger_events = [
            ev for ev in self.events
            if ev.component is not None
            and ev.time >= self.warmup
            and ev.to_state in trigger_states.get(ev.component, set())
            and (ev.from_state is None or ev.from_state not in trigger_states.get(ev.component, set()))
        ]

        for source_ev in trigger_events:
            for target_ev in self.events:
                if target_ev.component is None:
                    continue
                if target_ev.component == source_ev.component:
                    continue
                delay = target_ev.time - source_ev.time
                if delay <= 0 or delay > time_window:
                    continue
                # Only degradation transitions count
                if target_ev.to_state <= target_ev.from_state:
                    continue
                # Filter to valid model edges if provided
                if valid_edges is not None:
                    if (source_ev.component, target_ev.component) not in valid_edges:
                        continue
                cascades.append({
                    'source_id': source_ev.component,
                    'source_time': source_ev.time,
                    'source_from': source_ev.from_state,
                    'source_to': source_ev.to_state,
                    'target_id': target_ev.component,
                    'target_time': target_ev.time,
                    'target_from': target_ev.from_state,
                    'target_to': target_ev.to_state,
                    'delay': delay,
                })
        return cascades

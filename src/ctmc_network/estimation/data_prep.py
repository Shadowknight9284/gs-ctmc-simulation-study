"""
Data preparation and log parsing utilities for CTMC parameter estimation.
"""

import numpy as np
from typing import Dict, List, Tuple
from ctmc_network.core.network import Network
from ctmc_network.simulation.trajectory import Trajectory


def compute_exposures_and_counts(
    network: Network,
    trajectories: List[Trajectory]
) -> Tuple[Dict, Dict]:
    """
    Compute exposures and transition counts for all components from trajectories.

    Parameters
    ----------
    network : Network
    trajectories : list of Trajectory

    Returns
    -------
    exposures : dict
        { component_id: { (k, parent_activation_tuple): float } }
    counts : dict
        { component_id: { (k, l, parent_activation_tuple): int } }
    """
    exposures = {}
    counts = {}

    for cid in network.components:
        exposures[cid] = {}
        counts[cid] = {}

    for traj in trajectories:
        events = traj.events
        n_events = len(events)
        if n_events == 0:
            continue

        for i in range(n_events):
            # Determine the interval duration
            t_curr = events[i].time
            if i < n_events - 1:
                t_next = events[i+1].time
            else:
                t_next = traj.T_max

            dt = t_next - t_curr
            if dt <= 0:
                continue

            # Current joint state
            states = events[i].states

            # For each component, accumulate exposure
            for cid, comp in network.components.items():
                k = states[cid]
                # Compute parent activation vector
                parents = network.parents[cid]
                a = tuple(1 if states[p] in network.components[p].trigger_states else 0 for p in parents)

                key = (k, a)
                exposures[cid][key] = exposures[cid].get(key, 0.0) + dt

            # Accumulate transition count if there is a next event and it transitioned
            if i < n_events - 1:
                next_ev = events[i+1]
                fired_comp = next_ev.component
                if fired_comp is not None:
                    k = next_ev.from_state
                    l = next_ev.to_state
                    # Parents state BEFORE transition is the current state
                    parents = network.parents[fired_comp]
                    a = tuple(1 if states[p] in network.components[p].trigger_states else 0 for p in parents)

                    key = (k, l, a)
                    counts[fired_comp][key] = counts[fired_comp].get(key, 0) + 1

    return exposures, counts

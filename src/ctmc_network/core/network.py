"""
Network: the directed graph G=(V,E) with all components and dependency weights.

Responsibilities:
  - Store all Component objects
  - Store all theta weight tensors keyed by (source_id, target_id)
  - Compute effective rates given current system state
  - Export parameters for serialization
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
from ctmc_network.core.component import Component


class Network:
    """
    Directed graph of CTMC components with dependency weights.

    Parameters
    ----------
    (Built incrementally via add_component and add_dependency)

    Attributes
    ----------
    components : dict {str: Component}
        All components keyed by component_id.
    edges : dict {(str, str): np.ndarray}
        Dependency weight tensors keyed by (source_id, target_id).
        theta[(src, tgt)] has shape (m_tgt, m_tgt).
    parents : dict {str: list of str}
        For each component, list of its parent component IDs.
    children : dict {str: list of str}
        For each component, list of its child component IDs.
    """

    def __init__(self):
        self.components: Dict[str, Component] = {}
        self.edges: Dict[Tuple[str, str], np.ndarray] = {}
        self.parents: Dict[str, List[str]] = {}
        self.children: Dict[str, List[str]] = {}

    def add_component(self, component: Component) -> None:
        """
        Add a component to the network.

        Parameters
        ----------
        component : Component
            A validated Component instance.

        Raises
        ------
        TypeError
            If component is not a Component instance.
        ValueError
            If a component with the same ID already exists.
        """
        if not isinstance(component, Component):
            raise TypeError(
                f"add_component expects a Component instance, got {type(component).__name__}."
            )
        cid = component.component_id
        if cid in self.components:
            raise ValueError(f"Component '{cid}' already exists in network.")
        self.components[cid] = component
        self.parents[cid] = []
        self.children[cid] = []

    def add_dependency(self, source_id: str, target_id: str,
                       theta: np.ndarray) -> None:
        """
        Add a directed dependency edge with weight matrix or 5D coupling tensor.

        Parameters
        ----------
        source_id : str
            ID of the upstream (influencing) component.
        target_id : str
            ID of the downstream (influenced) component.
        theta : np.ndarray
            Weight tensor. Can be:
            - 2D weight matrix of shape (m_target, m_target) for standard trigger-state influence.
              This is converted to a 5D tensor internally by broadcasting.
            - 5D coupling tensor of shape (m_source, m_source, m_target, m_target, m_target).
              No magnitude constraint. Diagonal entries for target state transitions are set to 0.

        Raises
        ------
        ValueError
            If source or target not in network, source == target, an edge
            already exists for this (source_id, target_id) pair, or theta
            shape mismatch.
        """
        if source_id not in self.components:
            raise ValueError(f"Source component '{source_id}' not in network.")
        if target_id not in self.components:
            raise ValueError(f"Target component '{target_id}' not in network.")
        if source_id == target_id:
            raise ValueError(
                f"Self-dependencies are not supported: source and target are both '{source_id}'."
            )
        if (source_id, target_id) in self.edges:
            raise ValueError(
                f"Dependency edge ('{source_id}' -> '{target_id}') already exists. "
                "Calling add_dependency again on the same pair would silently "
                "duplicate the theta contribution to the effective rate."
            )

        m_src = self.components[source_id].n_states
        m_tgt = self.components[target_id].n_states
        theta = np.array(theta, dtype=float)

        if theta.ndim == 2:
            if theta.shape != (m_tgt, m_tgt):
                raise ValueError(
                    f"2D theta shape {theta.shape} != ({m_tgt},{m_tgt}) "
                    f"for target '{target_id}'."
                )
            # Broadcast 2D weight matrix to 5D: theta[i, j, k, u, v] = theta[u, v]
            # only if physical current state j is in source trigger_states.
            new_tensor = np.zeros((m_src, m_src, m_tgt, m_tgt, m_tgt))
            src_comp = self.components[source_id]
            for i in range(m_src):
                for j in range(m_src):
                    if j in src_comp.trigger_states:
                        new_tensor[i, j, :, :, :] = theta[np.newaxis, :, :]
            theta = new_tensor
        elif theta.ndim == 5:
            if theta.shape != (m_src, m_src, m_tgt, m_tgt, m_tgt):
                raise ValueError(
                    f"5D theta shape {theta.shape} != ({m_src},{m_src},{m_tgt},{m_tgt},{m_tgt}) "
                    f"for source '{source_id}' and target '{target_id}'."
                )
        else:
            raise ValueError(
                f"Unsupported theta dimensions: {theta.ndim}. "
                f"Must be 2D (m_tgt, m_tgt) or 5D (m_src, m_src, m_tgt, m_tgt, m_tgt)."
            )

        # Zero out target diagonals: Theta[i, j, k, u, u] = 0.0
        for i in range(m_src):
            for j in range(m_src):
                for k in range(m_tgt):
                    np.fill_diagonal(theta[i, j, k], 0.0)

        self.edges[(source_id, target_id)] = theta
        self.parents[target_id].append(source_id)
        self.children[source_id].append(target_id)

    def get_effective_rate(self, target_id: str, k: int, l: int,
                           current_states: Dict[str, int],
                           previous_states: Optional[Dict[str, Optional[int]]] = None,
                           states_at_last_parent_transition: Optional[Dict[Tuple[str, str], int]] = None,
                           t: float = 0.0) -> float:
        """
        Compute the effective transition rate for target_id: k → l.

        Parameters
        ----------
        target_id : str
            Component whose rate is being computed.
        k : int
            Source state (current state of target).
        l : int
            Destination state.
        current_states : dict {str: int}
            Current state of every component in the network.
        previous_states : dict {str: int}, optional
            Previous physical state of components.
        states_at_last_parent_transition : dict {(str, str): int}, optional
            Target state at the moment of each parent's transition, keyed by (parent_id, target_id).
        t : float, optional
            Simulation time, used to select the active generator matrix
            for components with a non-homogeneous Q_schedule (see
            Component.active_Q). Defaults to 0.0, which is exact for
            time-homogeneous components (the common case) regardless of
            the true simulation time, since their Q never changes.

        Returns
        -------
        float
            Effective rate >= 0. Returns 0.0 if Q[k,l] == 0.
        """
        comp = self.components[target_id]
        lambda_base = comp.active_Q(t)[k, l]
        if lambda_base <= 0.0:
            return 0.0

        Theta = 0.0
        for src_id in self.parents[target_id]:
            src_comp = self.components[src_id]
            
            src_curr = current_states.get(src_id, src_comp.current_state)
            
            src_prev = None
            if previous_states is not None:
                src_prev = previous_states.get(src_id)
            if src_prev is None:
                src_prev = src_comp.previous_state
            if src_prev is None:
                src_prev = src_comp.initial_state
                
            tgt_at_event = None
            if states_at_last_parent_transition is not None:
                tgt_at_event = states_at_last_parent_transition.get((src_id, target_id))
            if tgt_at_event is None:
                tgt_at_event = comp.state_at_last_parent_transition.get(src_id)
            if tgt_at_event is None:
                tgt_at_event = comp.initial_state

            theta_tensor = self.edges[(src_id, target_id)]
            if theta_tensor.ndim == 2:
                if src_curr in src_comp.trigger_states:
                    Theta += theta_tensor[k, l]
            else:
                Theta += theta_tensor[src_prev, src_curr, tgt_at_event, k, l]

        return lambda_base * np.exp(Theta)

    def get_all_effective_rates(self, current_states: Dict[str, int],
                                previous_states: Optional[Dict[str, Optional[int]]] = None,
                                states_at_last_parent_transition: Optional[Dict[Tuple[str, str], int]] = None,
                                t: float = 0.0) -> Dict:
        """
        Compute ALL non-zero effective rates for current system state.

        Parameters
        ----------
        t : float, optional
            Simulation time, forwarded to get_effective_rate for
            Q_schedule-aware components. See get_effective_rate.

        Returns
        -------
        dict { (target_id, k, l): float }
            All (component, from_state, to_state) → effective_rate pairs
            with rate > 0. Used by the Gillespie simulator.
        """
        rate_table = {}
        for cid, comp in self.components.items():
            k = current_states[cid]
            for l in range(comp.n_states):
                if l == k:
                    continue
                r = self.get_effective_rate(
                    cid, k, l, current_states, previous_states, states_at_last_parent_transition, t
                )
                if r > 0.0:
                    rate_table[(cid, k, l)] = r
        return rate_table

    def reset_all(self) -> None:
        """Reset all components to their initial states."""
        for comp in self.components.values():
            comp.reset()

    def get_current_states(self) -> Dict[str, int]:
        """Return snapshot of current states of all components."""
        return {cid: comp.current_state for cid, comp in self.components.items()}

    def to_dict(self) -> dict:
        """Serialize network parameters to a plain dict (for saving/loading)."""
        return {
            'components': {
                cid: {
                    'Q': comp.Q.tolist(),
                    'trigger_states': list(comp.trigger_states),
                    'state_labels': comp.state_labels,
                    'initial_state': comp.initial_state,
                    'Q_schedule': (
                        [[t_start, Q_regime.tolist()] for t_start, Q_regime in comp.Q_schedule]
                        if comp.Q_schedule else None
                    ),
                }
                for cid, comp in self.components.items()
            },
            'edges': {
                f'{src}→{tgt}': theta.tolist()
                for (src, tgt), theta in self.edges.items()
            }
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'Network':
        """Deserialize from dict produced by to_dict()."""
        net = cls()
        for cid, params in d['components'].items():
            q_schedule = params.get('Q_schedule')
            comp = Component(
                component_id=cid,
                Q=np.array(params['Q']),
                trigger_states=set(params['trigger_states']),
                state_labels=params.get('state_labels'),
                initial_state=params.get('initial_state', 0),
                Q_schedule=(
                    [(t_start, np.array(Q_regime)) for t_start, Q_regime in q_schedule]
                    if q_schedule else None
                ),
            )
            net.add_component(comp)
        for edge_key, theta_list in d['edges'].items():
            src, tgt = edge_key.split('→')
            net.add_dependency(src, tgt, np.array(theta_list))
        return net

"""
Component: a single node in the CTMC network.

A Component stores:
  - Its baseline generator matrix Q
  - Its trigger state set T
  - Its current state (mutable during simulation)
  - Its state labels (optional, for readability)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple


@dataclass
class Component:
    """
    A single component in the CTMC network.

    Parameters
    ----------
    component_id : str
        Unique identifier (e.g., 'G1', 'T1').
    Q : np.ndarray, shape (m, m)
        Baseline generator matrix. Must satisfy:
        - Off-diagonal entries >= 0
        - Row sums == 0
        Validated on construction.
    trigger_states : set of int
        States that activate this component's influence on its children.
        Typically {1} for a 2-state component (failed state).
    state_labels : list of str, optional
        Human-readable labels for states, e.g. ['working', 'failed'].
        If None, defaults to ['state_0', 'state_1', ...].
    initial_state : int, optional
        Starting state for simulation. Defaults to 0.
    Q_schedule : list of (float, np.ndarray), optional
        Piecewise-constant time-varying generator overrides, for
        non-homogeneous simulation (paper Section 8.4, "Non-homogeneous
        GS-CTMC"). Each entry (t_start, Q_regime) means: from t_start
        onward (until the next entry's t_start, or indefinitely for the
        last entry), the component's active generator is Q_regime
        instead of the baseline Q. t_start values must be strictly
        increasing and > 0 (the baseline Q already covers [0, first
        t_start)). Each Q_regime is validated as a proper generator of
        the same shape as Q. Defaults to None (time-homogeneous, the
        original behavior - Q is used for the entire simulation).

    Attributes
    ----------
    n_states : int
        Number of states (= Q.shape[0]).
    current_state : int
        Mutable state used during simulation. Reset by simulator.

    Examples
    --------
    >>> import numpy as np
    >>> Q = np.array([[-0.05, 0.05], [0.5, -0.5]])
    >>> comp = Component('G1', Q, trigger_states={1})
    >>> comp.n_states
    2
    >>> comp.is_in_trigger_state()
    False
    """

    component_id: str
    Q: np.ndarray
    trigger_states: Set[int]
    state_labels: Optional[List[str]] = None
    initial_state: int = 0
    Q_schedule: Optional[List[Tuple[float, np.ndarray]]] = None

    def __post_init__(self):
        self.Q = np.array(self.Q, dtype=float)
        self.n_states = self.Q.shape[0]
        self.current_state = self.initial_state
        self.previous_state = None
        self.state_at_last_parent_transition = {}  # dict mapping parent_id -> target_state_at_event
        if self.state_labels is None:
            self.state_labels = [f'state_{i}' for i in range(self.n_states)]
        # Validate on construction
        from ctmc_network.core.validators import validate_generator
        validate_generator(self.Q, component_id=self.component_id)

        invalid_trigger_states = {s for s in self.trigger_states if not (0 <= s < self.n_states)}
        if invalid_trigger_states:
            raise ValueError(
                f"Component '{self.component_id}': trigger_states {sorted(invalid_trigger_states)} "
                f"out of range for {self.n_states}-state component (valid range: 0..{self.n_states - 1})."
            )

        if self.Q_schedule is not None:
            validated_schedule = []
            prev_t = 0.0
            for t_start, Q_regime in self.Q_schedule:
                if t_start <= prev_t:
                    raise ValueError(
                        f"Component '{self.component_id}': Q_schedule t_start values must be "
                        f"strictly increasing and > 0, got t_start={t_start} after {prev_t}."
                    )
                Q_regime = np.array(Q_regime, dtype=float)
                if Q_regime.shape != self.Q.shape:
                    raise ValueError(
                        f"Component '{self.component_id}': Q_schedule entry at t_start={t_start} "
                        f"has shape {Q_regime.shape}, expected {self.Q.shape} to match baseline Q."
                    )
                validate_generator(Q_regime, component_id=f"{self.component_id} (Q_schedule@{t_start})")
                validated_schedule.append((t_start, Q_regime))
                prev_t = t_start
            self.Q_schedule = validated_schedule

    def active_Q(self, t: float) -> np.ndarray:
        """
        Return the generator matrix active at time t, accounting for
        Q_schedule. Returns the baseline Q if Q_schedule is None or if
        t precedes every scheduled t_start.
        """
        if not self.Q_schedule:
            return self.Q
        active = self.Q
        for t_start, Q_regime in self.Q_schedule:
            if t >= t_start:
                active = Q_regime
            else:
                break
        return active

    def is_in_trigger_state(self) -> bool:
        """Return True if current_state is in trigger_states."""
        return self.current_state in self.trigger_states

    def get_label(self, state: int) -> str:
        """Return human-readable label for state integer."""
        return self.state_labels[state]

    def reset(self):
        """Reset enriched state variables to initial values (called before each simulation run)."""
        self.current_state = self.initial_state
        self.previous_state = None
        self.state_at_last_parent_transition = {}

    def __repr__(self):
        return (f"Component(id={self.component_id!r}, "
                f"n_states={self.n_states}, "
                f"current_state={self.get_label(self.current_state)!r}, "
                f"previous_state={self.previous_state!r})")

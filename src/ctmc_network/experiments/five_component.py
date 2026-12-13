"""
Five-component power infrastructure example.

Components:
    G1 — Generator         (2 states: working=0, failed=1)
    T1 — Transformer       (2 states: working=0, failed=1)
    S1 — Substation        (2 states: working=0, failed=1)
    L1 — Distribution Line 1  (2 states)
    L2 — Distribution Line 2  (2 states)

Dependency topology (directed edges) — EXACTLY 4 MODEL EDGES:
    G1 → T1   (generator failure stresses transformer)
    T1 → S1   (transformer failure stresses substation)
    G1 → L1   (generator failure stresses line 1)
    S1 → L2   (substation failure stresses line 2)

VALID_EDGES defines the authoritative set of model edges. Only these 4
pairs are used for cascade rate computation. Co-failure correlations along
indirect paths are NOT parameters of this model and are excluded.

CASCADE_DETECTION_WINDOW: 1.0 day. A cascade event is defined as:
  source enters trigger state (failed=1) at time t;
  target transitions to a higher (worse) state within (t, t + 1.0 day].

Parameters NOTE:
    These are ILLUSTRATIVE values for computational demonstration.
    They do not represent a real grid. See IEEE Gold Book (Std 493-2007)
    and IEC 60300-3-4 for realistic values.
    Realistic large generator MTTF: 1000-10000 hours.
    Here we use MTTF = 480 hours (0.05/day) = degraded/aging asset.

Theta values:
    theta > 0: upstream failure increases downstream failure rate
    theta < 0: upstream failure decreases downstream repair rate (congestion)
"""

import sys
import numpy as np
from ctmc_network.core.component import Component
from ctmc_network.core.network import Network

# ── Experiment constants ───────────────────────────────────────────────────────
WARMUP_DAYS: float = 50.0     # Warm-up period (excluded from availability statistics)
                               # Justification: max per-component mixing time ~1 day
                               # (1/mu_min); 5-component joint mixing ~10 days;
                               # 50 days is >5x conservative bound.
T_MAX: float = 1_000.0        # Simulation horizon in days
N_REPS: int = 10_000          # Monte Carlo replications for paper results
CASCADE_DETECTION_WINDOW: float = 1.0  # days (reported in paper Table 3 footnote)

# Authoritative model edge set — ONLY these 4 pairs produce causal cascade effects.
# Co-failure correlations along non-edge paths are excluded from Table 3.
VALID_EDGES: frozenset = frozenset([
    ("G1", "T1"),
    ("G1", "L1"),
    ("T1", "S1"),
    ("S1", "L2"),
])


def build_five_component_network(
    use_dependencies: bool = True,
) -> Network:
    """
    Build the five-component power grid example network.

    Parameters
    ----------
    use_dependencies : bool
        If True, add dependency edges (dependent model).
        If False, return independent model (all theta = 0).

    Returns
    -------
    Network
    """
    net = Network()

    # --- Components ---
    # Q = [[-lambda_01, lambda_01], [lambda_10, -lambda_10]]
    # lambda_01 = failure rate (1/day), lambda_10 = repair rate (1/day)
    # Analytical availability: A = lambda_10 / (lambda_01 + lambda_10)
    components_params = {
        # id     lambda_01  lambda_10   MTTF        A_ind
        'G1': (0.100,  1.000),   # MTTF=10d, MTTR=1d,  A=0.9091 [ILLUSTRATIVE]
        'T1': (0.064,  1.000),   # MTTF=15.6d, MTTR=1d, A=0.9375
        'S1': (0.050,  1.000),   # MTTF=20d, MTTR=1d,  A=0.9524
        'L1': (0.050,  1.000),   # MTTF=20d, MTTR=1d,  A=0.9524
        'L2': (0.062,  1.000),   # MTTF=16.1d, MTTR=1d, A=0.9412
    }

    for cid, (lam01, lam10) in components_params.items():
        Q = np.array([[-lam01, lam01], [lam10, -lam10]])
        comp = Component(
            component_id=cid,
            Q=Q,
            trigger_states={1},  # "failed" state triggers influence
            state_labels=['working', 'failed'],
            initial_state=0,
        )
        net.add_component(comp)

    if use_dependencies:
        # Dependency edges: theta[k,l] for target's k→l transition
        # theta[0,1] > 0: parent failure increases target's failure rate
        # theta[1,0] < 0: parent failure may impede repair (congestion)

        # G1 → T1  (theta^{01} = 0.40 — highest log-rate increase in the network)
        theta_G1_T1 = np.array([[0.0,  0.40],
                                 [0.0,  0.0]])
        net.add_dependency('G1', 'T1', theta_G1_T1)

        # T1 → S1
        theta_T1_S1 = np.array([[0.0,  0.60],
                                 [0.0,  0.0]])
        net.add_dependency('T1', 'S1', theta_T1_S1)

        # G1 → L1
        theta_G1_L1 = np.array([[0.0,  0.35],
                                 [0.0,  0.0]])
        net.add_dependency('G1', 'L1', theta_G1_L1)

        # S1 → L2
        theta_S1_L2 = np.array([[0.0,  0.50],
                                 [0.0,  0.0]])
        net.add_dependency('S1', 'L2', theta_S1_L2)

    return net


def build_networks():
    """Convenience function returning (net_independent, net_dependent)."""
    return (
        build_five_component_network(use_dependencies=False),
        build_five_component_network(use_dependencies=True),
    )


def compute_independent_availability() -> dict:
    """
    Compute steady-state availability for each component independently.
    Formula: A_i = lambda_10 / (lambda_01 + lambda_10)
    All chains are ergodic (lambda_01 > 0, lambda_10 > 0, single communicating class).
    """
    from ctmc_network.core.validators import steady_state_availability_2state
    net = build_five_component_network(use_dependencies=False)
    return {
        cid: steady_state_availability_2state(comp.Q)
        for cid, comp in net.components.items()
    }


if __name__ == '__main__':
    import numpy as np
    print(f"Runtime: Python {sys.version}, NumPy {np.__version__}")
    avail = compute_independent_availability()
    print("Independent availabilities:", {k: f"{v:.4f}" for k, v in avail.items()})
    sys_a = np.prod(list(avail.values()))
    print(f"System availability (independent): {sys_a:.4f}")
    print(f"VALID_EDGES ({len(VALID_EDGES)} model edges):", sorted(VALID_EDGES))

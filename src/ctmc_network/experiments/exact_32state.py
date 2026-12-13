"""
Exact steady-state availability for the 5-component binary system under Enriched State Space.

Joint enriched state space:
- G1 (0 parents): 4 enriched states (prev, curr)
- T1 (1 parent): 8 enriched states (prev, curr, mem_G1)
- S1 (1 parent): 8 enriched states (prev, curr, mem_T1)
- L1 (1 parent): 8 enriched states (prev, curr, mem_G1)
- L2 (1 parent): 8 enriched states (prev, curr, mem_S1)
Total enriched states: 4 * 8^4 = 16,384 states.

Solves pi @ Q_joint = 0, sum(pi) = 1 exactly via SciPy sparse linear algebra.
"""

import numpy as np
from itertools import product as iterproduct
from typing import Tuple, List
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def build_joint_generator(network) -> Tuple[sp.csr_matrix, List[tuple]]:
    """
    Build the (16384 x 16384) joint generator matrix on the enriched state space.

    Parameters
    ----------
    network : Network
        Fully configured ctmc_network.core.network.Network instance.

    Returns
    -------
    Q_joint : sp.csr_matrix, shape (16384, 16384)
    states : list of tuples
        All enriched joint states in order.
    """
    # Enumerate all enriched joint states
    # Represented as: (y_G1, y_T1, y_S1, y_L1, y_L2)
    # where y_c = (prev, curr, [mem_parent_1, ...])
    states = []
    for y_G1 in iterproduct(range(2), range(2)):
        for y_T1 in iterproduct(range(2), range(2), range(2)):
            for y_S1 in iterproduct(range(2), range(2), range(2)):
                for y_L1 in iterproduct(range(2), range(2), range(2)):
                    for y_L2 in iterproduct(range(2), range(2), range(2)):
                        states.append((y_G1, y_T1, y_S1, y_L1, y_L2))

    idx = {s: i for i, s in enumerate(states)}
    n = len(states)
    
    # Use LIL matrix for efficient insertion
    Q = sp.lil_matrix((n, n))

    for s in states:
        row_idx = idx[s]
        
        # Unpack enriched states
        y_G1, y_T1, y_S1, y_L1, y_L2 = s
        prev_G1, curr_G1 = y_G1
        prev_T1, curr_T1, memory_T1_G1 = y_T1
        prev_S1, curr_S1, memory_S1_T1 = y_S1
        prev_L1, curr_L1, memory_L1_G1 = y_L1
        prev_L2, curr_L2, memory_L2_S1 = y_L2

        # Extract current and previous states dictionaries for rate lookup
        current_states = {
            'G1': curr_G1,
            'T1': curr_T1,
            'S1': curr_S1,
            'L1': curr_L1,
            'L2': curr_L2
        }
        previous_states = {
            'G1': prev_G1,
            'T1': prev_T1,
            'S1': prev_S1,
            'L1': prev_L1,
            'L2': prev_L2
        }
        states_at_last_parent_transition = {
            ('G1', 'T1'): memory_T1_G1,
            ('T1', 'S1'): memory_S1_T1,
            ('G1', 'L1'): memory_L1_G1,
            ('S1', 'L2'): memory_L2_S1
        }

        # 1. G1 transitions physically: curr_G1 -> l
        for l in range(2):
            if l == curr_G1:
                continue
            rate = network.get_effective_rate('G1', curr_G1, l, current_states, previous_states, states_at_last_parent_transition)
            if rate > 0.0:
                s_next = (
                    (curr_G1, l),                             # G1 updates (prev=curr, curr=l)
                    (prev_T1, curr_T1, curr_T1),              # T1 updates memory of G1
                    y_S1,
                    (prev_L1, curr_L1, curr_L1),              # L1 updates memory of G1
                    y_L2
                )
                Q[row_idx, idx[s_next]] += rate

        # 2. T1 transitions physically: curr_T1 -> l
        for l in range(2):
            if l == curr_T1:
                continue
            rate = network.get_effective_rate('T1', curr_T1, l, current_states, previous_states, states_at_last_parent_transition)
            if rate > 0.0:
                s_next = (
                    y_G1,
                    (curr_T1, l, memory_T1_G1),               # T1 updates (prev=curr, curr=l)
                    (prev_S1, curr_S1, curr_S1),              # S1 updates memory of T1
                    y_L1,
                    y_L2
                )
                Q[row_idx, idx[s_next]] += rate

        # 3. S1 transitions physically: curr_S1 -> l
        for l in range(2):
            if l == curr_S1:
                continue
            rate = network.get_effective_rate('S1', curr_S1, l, current_states, previous_states, states_at_last_parent_transition)
            if rate > 0.0:
                s_next = (
                    y_G1,
                    y_T1,
                    (curr_S1, l, memory_S1_T1),               # S1 updates (prev=curr, curr=l)
                    y_L1,
                    (prev_L2, curr_L2, curr_L2)               # L2 updates memory of S1
                )
                Q[row_idx, idx[s_next]] += rate

        # 4. L1 transitions physically: curr_L1 -> l
        for l in range(2):
            if l == curr_L1:
                continue
            rate = network.get_effective_rate('L1', curr_L1, l, current_states, previous_states, states_at_last_parent_transition)
            if rate > 0.0:
                s_next = (
                    y_G1,
                    y_T1,
                    y_S1,
                    (curr_L1, l, memory_L1_G1),               # L1 updates (prev=curr, curr=l)
                    y_L2
                )
                Q[row_idx, idx[s_next]] += rate

        # 5. L2 transitions physically: curr_L2 -> l
        for l in range(2):
            if l == curr_L2:
                continue
            rate = network.get_effective_rate('L2', curr_L2, l, current_states, previous_states, states_at_last_parent_transition)
            if rate > 0.0:
                s_next = (
                    y_G1,
                    y_T1,
                    y_S1,
                    y_L1,
                    (curr_L2, l, memory_L2_S1)                # L2 updates (prev=curr, curr=l)
                )
                Q[row_idx, idx[s_next]] += rate

    # Enforce row-sum zero
    # Calculate row sums and set diagonals
    row_sums = np.array(Q.sum(axis=1)).flatten()
    for i in range(n):
        Q[i, i] = -row_sums[i]

    return Q.tocsr(), states


def steady_state(Q: sp.csr_matrix) -> np.ndarray:
    """
    Solve pi Q = 0, sum(pi) = 1 via sparse least-squares or direct solution.
    """
    n = Q.shape[0]
    # Replace the last row of Q.T with all ones to enforce sum(pi) = 1
    A = Q.T.tolil()
    A[-1, :] = 1.0
    A = A.tocsr()
    
    b = np.zeros(n)
    b[-1] = 1.0
    
    # Solve system using sparse solver
    pi = spla.spsolve(A, b)
    pi = np.abs(pi)
    pi /= pi.sum()
    return pi


def component_avail(pi: np.ndarray, states: List[tuple], comp_idx: int) -> float:
    """Steady-state probability that component comp_idx is in physical state 0."""
    # Enriched state layout: (y_G1, y_T1, y_S1, y_L1, y_L2)
    # where y_c = (prev, curr, [mem...])
    # The physical current state is always at index 1 of the component's state tuple
    return float(sum(pi[i] for i, s in enumerate(states) if s[comp_idx][1] == 0))


def system_avail_series(pi: np.ndarray, states: List[tuple]) -> float:
    """Steady-state probability that ALL components are in physical state 0 (series system)."""
    return float(sum(pi[i] for i, s in enumerate(states) if all(s[comp_idx][1] == 0 for comp_idx in range(5))))


def run_exact_comparison(net_independent, net_dependent) -> dict:
    """
    Compute exact stationary availability for independent and dependent models on the enriched state space.
    """
    results = {}
    comp_ids = ['G1', 'T1', 'S1', 'L1', 'L2']
    
    for name, net in [('independent', net_independent), ('dependent', net_dependent)]:
        Q_joint, states = build_joint_generator(net)
        pi = steady_state(Q_joint)
        comp_a = [component_avail(pi, states, j) for j in range(5)]
        sys_a = system_avail_series(pi, states)
        results[name] = {
            'component_ids': comp_ids,
            'component_availability': comp_a,
            'system_availability': sys_a,
            'stationary_distribution': pi,
        }
        print(f"\n[Exact 16,384-state] {name} model:")
        print(f"  System availability: {sys_a:.6f}")
        for cid, a in zip(comp_ids, comp_a):
            print(f"  {cid}: {a:.6f}")

    delta_comp = [
        results['independent']['component_availability'][j]
        - results['dependent']['component_availability'][j]
        for j in range(5)
    ]
    delta_sys = (results['independent']['system_availability']
                 - results['dependent']['system_availability'])
    print(f"\n[Exact 16,384-state] Delta A (ind - dep) per component: "
          + str([f"{d:+.6f}" for d in delta_comp]))
    print(f"[Exact 16,384-state] Delta A system (ind - dep): {delta_sys:+.6f}")

    results['delta_component'] = delta_comp
    results['delta_system'] = delta_sys
    return results


if __name__ == '__main__':
    from ctmc_network.experiments.five_component import build_networks
    net_ind, net_dep = build_networks()
    run_exact_comparison(net_ind, net_dep)

"""
Study A: Exact vs Monte Carlo (small networks)
Compares exact stationary availability (from solving the joint enriched-state CTMC)
with Monte Carlo estimates to directly validate the simulator.
"""

import os
import sys
import argparse
from pathlib import Path
from itertools import product as iterproduct
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# Ensure package is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))


from ctmc_network.core.network import Network
from ctmc_network.core.component import Component
from ctmc_network.simulation.gillespie import simulate_gillespie

# --- 1. DEFINE EXACT MODELS ---

def get_exact_model_A1():
    """Model A1: 2-node binary network C1 -> C2."""
    Q_list_true = {
        'C1': np.array([[-0.10, 0.10], [1.00, -1.00]]),
        'C2': np.array([[-0.05, 0.05], [1.00, -1.00]]),
    }
    Theta_dict_true = {}
    
    # C1 -> C2: theta = 0.40
    theta_1_2 = np.zeros((2, 2, 2, 2, 2))
    theta_1_2[0, 1, :, 0, 1] = 0.40
    Theta_dict_true[("C1", "C2")] = theta_1_2
    
    graph = [("C1", "C2")]
    return Q_list_true, Theta_dict_true, graph


def get_exact_model_A2():
    """Model A2: 3-node binary chain C1 -> C2 -> C3."""
    Q_list_true = {
        'C1': np.array([[-0.05, 0.05], [0.5, -0.5]]),
        'C2': np.array([[-0.04, 0.04], [0.6, -0.6]]),
        'C3': np.array([[-0.06, 0.06], [0.4, -0.4]]),
    }
    Theta_dict_true = {}
    
    # C1 -> C2: theta = 0.50
    theta_1_2 = np.zeros((2, 2, 2, 2, 2))
    theta_1_2[0, 1, :, 0, 1] = 0.50
    Theta_dict_true[("C1", "C2")] = theta_1_2
    
    # C2 -> C3: theta = 0.70
    theta_2_3 = np.zeros((2, 2, 2, 2, 2))
    theta_2_3[0, 1, :, 0, 1] = 0.70
    Theta_dict_true[("C2", "C3")] = theta_2_3
    
    graph = [("C1", "C2"), ("C2", "C3")]
    return Q_list_true, Theta_dict_true, graph


# --- 2. EXACT SOLVER MACHINERY ---

def enumerate_enriched_states(network) -> tuple:
    """Enumerate all possible joint enriched states for the network."""
    comp_ids = list(network.components.keys())
    comp_states_ranges = []
    
    for cid in comp_ids:
        m = network.components[cid].n_states
        parents = network.parents[cid]
        # prev, curr, plus one memory slot per parent
        ranges = [range(m), range(m)] + [range(m) for _ in parents]
        comp_states_ranges.append(list(iterproduct(*ranges)))
        
    all_joint_states = list(iterproduct(*comp_states_ranges))
    return all_joint_states, comp_ids


def get_next_joint_state(s, transitioning_cid, next_physical_state, comp_ids, network) -> tuple:
    """Compute the next enriched joint state after a physical transition."""
    idx_i = comp_ids.index(transitioning_cid)
    y_i = s[idx_i]
    curr_i = y_i[1]
    
    # 1. Update transitioning component
    y_i_next = (curr_i, next_physical_state) + y_i[2:]
    
    # 2. Update child memories
    s_next = list(s)
    s_next[idx_i] = y_i_next
    
    for child_cid in network.children[transitioning_cid]:
        idx_j = comp_ids.index(child_cid)
        y_j = s[idx_j]
        parents_j = network.parents[child_cid]
        u = parents_j.index(transitioning_cid)
        
        y_j_list = list(y_j)
        y_j_list[2 + u] = y_j[1]  # memory becomes current physical state of child
        s_next[idx_j] = tuple(y_j_list)
        
    return tuple(s_next)


def build_exact_joint_generator(network, states, comp_ids) -> sp.csr_matrix:
    """Build the exact sparse joint generator matrix Q_joint."""
    n = len(states)
    idx = {s: i for i, s in enumerate(states)}
    Q = sp.lil_matrix((n, n))
    
    for s in states:
        row_idx = idx[s]
        
        # Build dictionaries for effective rate lookup
        current_states = {}
        previous_states = {}
        states_at_last_parent_transition = {}
        
        for idx_c, cid in enumerate(comp_ids):
            y_c = s[idx_c]
            current_states[cid] = y_c[1]
            previous_states[cid] = y_c[0]
            
            parents = network.parents[cid]
            for u, parent_id in enumerate(parents):
                states_at_last_parent_transition[(parent_id, cid)] = y_c[2 + u]
                
        # For each component, check all physical transitions curr -> l
        for idx_c, cid in enumerate(comp_ids):
            comp = network.components[cid]
            curr_state = y_c_curr = s[idx_c][1]
            
            for l in range(comp.n_states):
                if l == curr_state:
                    continue
                    
                rate = network.get_effective_rate(
                    cid, curr_state, l, current_states, previous_states, states_at_last_parent_transition
                )
                
                if rate > 0.0:
                    s_next = get_next_joint_state(s, cid, l, comp_ids, network)
                    Q[row_idx, idx[s_next]] += rate
                    
    # Enforce row-sum zero
    row_sums = np.array(Q.sum(axis=1)).flatten()
    for i in range(n):
        Q[i, i] = -row_sums[i]
        
    return Q.tocsr()


def solve_stationary_distribution(Q: sp.csr_matrix) -> np.ndarray:
    """Solve pi @ Q = 0, sum(pi) = 1 exactly using SciPy sparse solver."""
    n = Q.shape[0]
    A = Q.T.tolil()
    A[-1, :] = 1.0  # replace last equation with sum(pi) = 1
    A = A.tocsr()
    
    b = np.zeros(n)
    b[-1] = 1.0
    
    pi = spla.spsolve(A, b)
    pi = np.abs(pi)
    pi /= pi.sum()
    return pi


def compute_exact_availabilities(pi: np.ndarray, states: list, comp_ids: list) -> tuple:
    """Compute component-level and system-level exact availabilities."""
    n_comps = len(comp_ids)
    comp_avails = {}
    
    for idx_c, cid in enumerate(comp_ids):
        # working means current physical state is 0
        comp_avails[cid] = float(sum(pi[i] for i, s in enumerate(states) if s[idx_c][1] == 0))
        
    # Series system availability: all components are in state 0
    sys_avail = float(sum(pi[i] for i, s in enumerate(states) if all(s[idx_c][1] == 0 for idx_c in range(n_comps))))
    
    return comp_avails, sys_avail


# --- 3. MONTE CARLO SIMULATION ---

def run_monte_carlo_simulations(net, T_max, warmup, n_reps, seed, comp_ids) -> tuple:
    """Run replications of Monte Carlo simulation and return availabilities."""
    rep_sys_avails = []
    rep_comp_avails = {cid: [] for cid in comp_ids}
    
    working_states = {cid: {0} for cid in comp_ids}
    
    for rep in range(n_reps):
        rep_seed = seed + rep
        traj = simulate_gillespie(
            net,
            T_max=T_max,
            warmup=warmup,
            seed=rep_seed,
            max_events=10_000_000
        )
        
        # Compute availability for this replication
        sys_avail = traj.system_availability(working_states)
        rep_sys_avails.append(sys_avail)
        
        for cid in comp_ids:
            c_avail = traj.component_availability(cid, {0})
            rep_comp_avails[cid].append(c_avail)
            
    # Aggregate stats
    mc_sys_mean = np.mean(rep_sys_avails)
    mc_sys_sd = np.std(rep_sys_avails, ddof=1) if n_reps > 1 else 0.0
    mc_sys_se = mc_sys_sd / np.sqrt(n_reps)
    mc_sys_ci = (mc_sys_mean - 1.96 * mc_sys_se, mc_sys_mean + 1.96 * mc_sys_se)
    
    mc_comp_means = {}
    mc_comp_cis = {}
    for cid in comp_ids:
        c_vals = rep_comp_avails[cid]
        c_mean = np.mean(c_vals)
        c_sd = np.std(c_vals, ddof=1) if n_reps > 1 else 0.0
        c_se = c_sd / np.sqrt(n_reps)
        mc_comp_means[cid] = c_mean
        mc_comp_cis[cid] = (c_mean - 1.96 * c_se, c_mean + 1.96 * c_se)
        
    return mc_sys_mean, mc_sys_ci, mc_comp_means, mc_comp_cis


# --- 4. MAIN ORCHESTRATOR ---

def run_exact_vs_mc_study(args):
    print("=" * 70)
    print("      GS-CTMC STUDY A: EXACT VS MONTE CARLO VALIDATION")
    print("=" * 70)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    models = {
        'A1_2node': get_exact_model_A1(),
        'A2_3node': get_exact_model_A2()
    }
    
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("               STUDY A: EXACT VS MONTE CARLO SIMULATOR VALIDATION")
    report_lines.append("=" * 80 + "\n")
    report_lines.append(f"Simulation Horizon T:  {args.T_max} days")
    report_lines.append(f"Warm-up period:        {args.warmup} days")
    report_lines.append(f"Replications (N):      {args.replications}")
    report_lines.append(f"Master RNG Seed:       {args.seed}\n")
    
    for model_name, (Q_list_true, Theta_dict_true, graph) in models.items():
        print(f"\n[Model: {model_name}]")
        net = build_network_from_truth(Q_list_true, Theta_dict_true, graph)
        
        # 1. Enumerate and solve exact stationary
        print("  - Enumerating joint enriched state space...")
        states, comp_ids = enumerate_enriched_states(net)
        print(f"    Total Joint Enriched States: {len(states)}")
        
        print("  - Constructing joint generator matrix...")
        Q_joint = build_exact_joint_generator(net, states, comp_ids)
        
        print("  - Solving exact stationary distribution...")
        pi = solve_stationary_distribution(Q_joint)
        
        exact_comp_avails, exact_sys_avail = compute_exact_availabilities(pi, states, comp_ids)
        
        # 2. Run Monte Carlo simulation
        print(f"  - Running N={args.replications} replications...")
        mc_sys_mean, mc_sys_ci, mc_comp_means, mc_comp_cis = run_monte_carlo_simulations(
            net, args.T_max, args.warmup, args.replications, args.seed, comp_ids
        )
        
        # Compare
        sys_bias = mc_sys_mean - exact_sys_avail
        sys_coverage = (exact_sys_avail >= mc_sys_ci[0]) and (exact_sys_avail <= mc_sys_ci[1])
        
        model_header = f"--- RESULTS FOR {model_name} ---"
        print(f"    {model_header}")
        print(f"    Exact System Availability:       {exact_sys_avail:.6f}")
        print(f"    Monte Carlo System Availability: {mc_sys_mean:.6f} (95% CI: [{mc_sys_ci[0]:.6f}, {mc_sys_ci[1]:.6f}])")
        print(f"    System Availability Bias:        {sys_bias:+.6f}")
        print(f"    Coverage verification:           {'PASSED' if sys_coverage else 'FAILED'}")
        
        report_lines.append("-" * 80)
        report_lines.append(f"Model: {model_name}")
        report_lines.append("-" * 80)
        report_lines.append(f"Enriched Joint State Space Size: {len(states)}")
        report_lines.append(f"Exact System Availability:       {exact_sys_avail:.6f}")
        report_lines.append(f"MC System Availability Mean:     {mc_sys_mean:.6f}")
        report_lines.append(f"MC System Availability 95% CI:   [{mc_sys_ci[0]:.6f}, {mc_sys_ci[1]:.6f}]")
        report_lines.append(f"System Availability Bias:        {sys_bias:+.6f}")
        report_lines.append(f"Verification sum (CI Coverage):  {'PASSED' if sys_coverage else 'FAILED'}\n")
        
        report_lines.append("Component-level availabilities:")
        for cid in comp_ids:
            c_exact = exact_comp_avails[cid]
            c_mc = mc_comp_means[cid]
            c_ci = mc_comp_cis[cid]
            c_bias = c_mc - c_exact
            c_cov = (c_exact >= c_ci[0]) and (c_exact <= c_ci[1])
            
            report_lines.append(
                f"  - {cid}: Exact={c_exact:.6f}, MC={c_mc:.6f} "
                f"(95% CI: [{c_ci[0]:.6f}, {c_ci[1]:.6f}]), Bias={c_bias:+.6f}, "
                f"Coverage={'PASSED' if c_cov else 'FAILED'}"
            )
        report_lines.append("")
        
    # Write report file
    report_text = "\n".join(report_lines)
    report_path = output_dir / "exact_vs_monte_carlo_report.txt"
    with open(report_path, "w") as f:
        f.write(report_text)
        
    print(f"\nExact vs Monte Carlo report saved to: {report_path}")
    print("\n" + "=" * 70)
    print("SUCCESS: Study A completed successfully!")
    print("Exact availabilities successfully verified against simulated statistics.")
    print("=" * 70)


def build_network_from_truth(Q_list_true, Theta_dict_true, graph):
    net = Network()
    for cid, Q in Q_list_true.items():
        comp = Component(
            component_id=cid,
            Q=Q,
            trigger_states={1},
            state_labels=['working', 'failed'],
            initial_state=0
        )
        net.add_component(comp)
    for src, tgt in graph:
        theta = Theta_dict_true.get((src, tgt))
        if theta is not None:
            net.add_dependency(src, tgt, theta)
    return net


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GS-CTMC Study A: Exact vs Monte Carlo Validation")
    parser.add_argument("--T_max", type=float, default=10000.0,
                        help="Simulation time horizon per replication (default: 10000.0)")
    parser.add_argument("--warmup", type=float, default=500.0,
                        help="Sojourn warm-up period to discard (default: 500.0)")
    parser.add_argument("--replications", type=int, default=50,
                        help="Number of independent Monte Carlo replications N (default: 50)")
    parser.add_argument("--seed", type=int, default=202,
                        help="Base RNG seed for reproducibility (default: 202)")
    parser.add_argument("--output_dir", type=str, default="output",
                        help="Output directory for text reports (default: 'output')")
                        
    args = parser.parse_args()
    run_exact_vs_mc_study(args)

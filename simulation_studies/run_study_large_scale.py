"""
GS-CTMC Study C: Large-Scale Reliability Case Study
Builds, simulates, estimates, and analyzes a realistic 55-node power grid network.
Quantifies cascade statistics, load-served indices, and parameter recovery.
"""

import os
import sys
import argparse
import warnings
from pathlib import Path
from typing import Tuple, Dict, List, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Ensure package is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))


from ctmc_network.core.network import Network
from ctmc_network.core.component import Component
from ctmc_network.simulation.gillespie import simulate_gillespie
from ctmc_network.estimation.data_prep import compute_exposures_and_counts
from ctmc_network.estimation.q_estimator import estimate_Q_mle
from ctmc_network.estimation.theta_estimator import estimate_theta_multi_parent
from run_study_estimation import estimate_theta_single_parent_robust

# --- 1. TOPOLOGY GENERATION ---

def generate_realistic_graph() -> Tuple[Dict[str, str], List[Tuple[str, str]]]:
    """
    Generate a realistic 55-node power grid topology.
    Nodes:
      - 10 Generators (GEN_0 to GEN_9): Source nodes (in-degree 0)
      - 5 Hub Buses (BUS_0 to BUS_4): Central routing units (high degree hubs)
      - 25 Transformers/Lines (XFMR_0 to XFMR_24): Transmission components
      - 15 Demand Loads (LOAD_0 to LOAD_14): Sink nodes (leaves, redundant feeds)
    """
    node_types = {}
    edges = []
    
    # 1. Add nodes and assign types
    for i in range(10):
        node_types[f"GEN_{i}"] = "GEN"
    for i in range(5):
        node_types[f"BUS_{i}"] = "BUS"
    for i in range(25):
        node_types[f"XFMR_{i}"] = "XFMR"
    for i in range(15):
        node_types[f"LOAD_{i}"] = "LOAD"
        
    # 2. Add GEN -> BUS edges (each bus fed by 2 redundant generators)
    for j in range(5):
        edges.append((f"GEN_{2*j}", f"BUS_{j}"))
        edges.append((f"GEN_{2*j+1}", f"BUS_{j}"))
        
    # 3. Add BUS -> XFMR edges (each bus feeds 5 transformers/lines)
    for j in range(5):
        for k in range(5):
            xfmr_idx = j * 5 + k
            edges.append((f"BUS_{j}", f"XFMR_{xfmr_idx}"))
            
    # 4. Add XFMR -> LOAD edges (each load fed by 2 redundant transformers/lines)
    # Total: 15 loads fed by 25 transformers in a meshed/redundant manner
    for m in range(15):
        # We loop transformers with wraps
        t1 = m % 25
        t2 = (m + 7) % 25
        edges.append((f"XFMR_{t1}", f"LOAD_{m}"))
        edges.append((f"XFMR_{t2}", f"LOAD_{m}"))
        
    return node_types, edges


def assign_realistic_parameters(
    node_types: Dict[str, str],
    edges: List[Tuple[str, str]],
    seed: int = 303
) -> Tuple[Dict[str, np.ndarray], Dict[Tuple[str, str], np.ndarray]]:
    """Assign physically plausible Q and theta parameters based on type rules."""
    rng = np.random.default_rng(seed)
    
    Q_list_true = {}
    Theta_dict_true = {}
    
    # Type-specific Q parameter ranges [failure_rate, repair_rate]
    type_ranges = {
        'GEN':  ((0.01, 0.04), (0.6, 1.0)),   # MTTF 25-100d, MTTR 1-1.6d
        'BUS':  ((0.001, 0.005), (1.0, 2.0)), # highly reliable
        'XFMR': ((0.005, 0.02),  (0.4, 0.8)),  # MTTF 50-200d, MTTR 1.25-2.5d
        'LOAD': ((0.015, 0.05),  (0.5, 1.0))   # MTTF 20-66d, MTTR 1-2d
    }
    
    # 1. Assign Q
    for cid, ntype in node_types.items():
        fail_range, repr_range = type_ranges[ntype]
        lam = rng.uniform(*fail_range)
        mu = rng.uniform(*repr_range)
        Q_list_true[cid] = np.array([[-lam, lam], [mu, -mu]])
        
    # 2. Assign theta failure-coupling weights (0.3 to 0.7)
    for src, tgt in edges:
        theta_val = rng.uniform(0.35, 0.75)
        theta_tensor = np.zeros((2, 2, 2, 2, 2))
        theta_tensor[0, 1, :, 0, 1] = theta_val
        Theta_dict_true[(src, tgt)] = theta_tensor
        
    return Q_list_true, Theta_dict_true


# --- 2. RELIABILITY SYSTEM STRUCTURE FUNCTION ---

def get_served_loads_fraction(states: Dict[str, int], node_types: Dict[str, str], edges: List[Tuple[str, str]]) -> float:
    """
    Compute fraction of loads served in the current state.
    A LOAD is served if:
      - LOAD is working (state 0)
      - AND at least one of its feeding branches (XFMR -> BUS -> GEN) is working.
    """
    # Build parents mapping for quick lookup
    parents_map = {}
    for src, tgt in edges:
        if tgt not in parents_map:
            parents_map[tgt] = []
        parents_map[tgt].append(src)
        
    loads = [cid for cid, ntype in node_types.items() if ntype == "LOAD"]
    n_served = 0
    
    for load in loads:
        if states[load] != 0:
            continue
            
        # Check if at least one branch is active
        # LOAD <- XFMR <- BUS <- GEN
        xfmrs = parents_map.get(load, [])
        served = False
        
        for xfmr in xfmrs:
            if states[xfmr] != 0:
                continue
            buses = parents_map.get(xfmr, [])
            for bus in buses:
                if states[bus] != 0:
                    continue
                gens = parents_map.get(bus, [])
                for gen in gens:
                    if states[gen] == 0:
                        served = True
                        break
                if served:
                    break
            if served:
                break
                
        if served:
            n_served += 1
            
    return n_served / len(loads) if len(loads) > 0 else 0.0


# --- 3. CASCADE EPISODE DIAGNOSTICS ---

def analyze_cascades(trajectory, network, window_days: float = 2.0) -> Tuple[List[int], List[int]]:
    """
    Identify cascade episodes triggered by GEN or BUS failures.
    Traces downstream component failures that occur within a cascade window.
    Returns lists of cascade sizes and propagation depths.
    """
    events = trajectory.events
    n_events = len(events)
    if n_events <= 1:
        return [], []
        
    cascade_sizes = []
    cascade_depths = []
    
    # Trace dependencies for depth calculation
    def get_max_depth(failed_set: set) -> int:
        # Build DAG of dependencies among failed components in this episode
        # Path length triggers: GEN -> BUS -> XFMR -> LOAD (max depth 3)
        depths = {cid: 0 for cid in failed_set}
        # Run Bellman-Ford style depth update
        for _ in range(5):
            for src, tgt in network.edges:
                if src in failed_set and tgt in failed_set:
                    depths[tgt] = max(depths[tgt], depths[src] + 1)
        return max(depths.values()) if depths else 0

    idx = 1
    while idx < n_events:
        ev = events[idx]
        # Check if this event represents a trigger failure (GEN or BUS transitioning 0 -> 1)
        is_trigger = (
            ev.component is not None and
            (ev.component.startswith("GEN_") or ev.component.startswith("BUS_")) and
            ev.from_state == 0 and ev.to_state == 1
        )
        
        if is_trigger:
            trigger_time = ev.time
            # Collect all failures occurring within [trigger_time, trigger_time + window]
            failed_in_episode = {ev.component}
            
            # Look ahead
            ahead = idx + 1
            while ahead < n_events and events[ahead].time <= trigger_time + window_days:
                sub_ev = events[ahead]
                if sub_ev.component is not None and sub_ev.from_state == 0 and sub_ev.to_state == 1:
                    # Verify it is downstream of our trigger (or already collected failures)
                    # For simplicity, if it fails and has a stress link to an active failed node, we collect it
                    has_coupling = False
                    for src in failed_in_episode:
                        if (src, sub_ev.component) in network.edges:
                            has_coupling = True
                            break
                    if has_coupling:
                        failed_in_episode.add(sub_ev.component)
                ahead += 1
                
            # Record cascade metrics if it propagated beyond the trigger
            if len(failed_in_episode) > 1:
                cascade_sizes.append(len(failed_in_episode))
                cascade_depths.append(get_max_depth(failed_in_episode))
                
            # Skip the ahead events to avoid overlapping episodes
            idx = ahead
        else:
            idx += 1
            
    return cascade_sizes, cascade_depths


# --- 4. CORE EXECUTION LOOP ---

def run_large_scale_study(args):
    print("=" * 75)
    print("      GS-CTMC STUDY C: LARGE-SCALE 55-NODE POWER GRID RELIABILITY")
    print("=" * 75)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # 1. Topology construction
    print("\n[Step 1] Constructing 55-node power grid topology...")
    node_types, graph_edges = generate_realistic_graph()
    print(f"  - Nodes: {len(node_types)} (GEN: 10, BUS: 5, XFMR: 25, LOAD: 15)")
    print(f"  - Stress Coupling Edges: {len(graph_edges)}")
    
    # 2. Parameters assignment
    print("\n[Step 2] Assigning physically plausible baseline rates and coupling tensors...")
    Q_true, Theta_true = assign_realistic_parameters(node_types, graph_edges, seed=args.seed)
    net = build_network_from_truth(Q_true, Theta_true, graph_edges)
    
    # 3. Simulate event data
    print("\n[Step 3] Simulating M={} large-scale trajectories (T={} days)...".format(args.datasets, args.T_max))
    trajectories = []
    
    # Track overall load served integration
    integrated_load_served = []
    
    for m in range(args.datasets):
        rep_seed = args.seed + 3_000_000 + m
        traj = simulate_gillespie(
            net,
            T_max=args.T_max,
            warmup=args.warmup,
            seed=rep_seed,
            max_events=1_000_000
        )
        trajectories.append(traj)
        
        # Calculate time-average load served for this replication
        # Integrate fraction of loads served over intervals post-warmup
        events = traj.events
        n_ev = len(events)
        total_time_stats = args.T_max - args.warmup
        
        time_integral = 0.0
        for idx in range(n_ev):
            t_curr = events[idx].time
            t_next = events[idx+1].time if idx < n_ev - 1 else args.T_max
            
            # Restrict to statistics window
            start = max(t_curr, args.warmup)
            end = min(t_next, args.T_max)
            if end > start:
                dt = end - start
                # served fraction in this state
                frac = get_served_loads_fraction(events[idx].states, node_types, graph_edges)
                time_integral += frac * dt
                
        integrated_load_served.append(time_integral / total_time_stats)
        print(f"  - Rep [{m+1}/{args.datasets}] simulated. Mean Loads Served = {integrated_load_served[-1]:.2%}")
        
    # Aggregate exposures and counts for the entire ensemble
    print("\n[Step 4] Extracting exposures and transition counts for parameter estimation...")
    exposures, counts = compute_exposures_and_counts(net, trajectories)
    
    # Fit parameters
    print("\n[Step 5] Fitting baseline rates Q and coupling weights theta...")
    warnings.simplefilter('ignore')
    
    est_results = []
    
    # A. Baseline Q estimation
    for cid, comp in net.components.items():
        parents = net.parents[cid]
        n_parents = len(parents)
        zero_config = tuple([0] * n_parents)
        
        for k in range(2):
            for l in range(2):
                if k == l:
                    continue
                q_t = Q_true[cid][k, l]
                
                T_unc = exposures[cid].get((k, zero_config), 0.0)
                n_unc = counts[cid].get((k, l, zero_config), 0)
                
                if T_unc > 0:
                    q_est = n_unc / T_unc
                    q_se = np.sqrt(q_est / T_unc) if q_est > 0 else (1.0 / T_unc)
                else:
                    q_est = 0.0
                    q_se = 1.0
                    
                est_results.append({
                    'param_type': 'Q',
                    'cid': cid,
                    'ntype': node_types[cid],
                    'label': f"{cid}_Q_{k}{l}",
                    'true': q_t,
                    'est': q_est,
                    'se': q_se,
                    'method': 'mle'
                })
                
    # B. Theta weight estimation
    for cid, comp in net.components.items():
        parents = net.parents[cid]
        n_parents = len(parents)
        if n_parents == 0:
            continue
            
        k, l = 0, 1  # failure-inducing transition
        
        if n_parents == 1:
            parent = parents[0]
            true_th = Theta_true[(parent, cid)][0, 1, 0, k, l]
            
            n_0 = counts[cid].get((k, l, (0,)), 0)
            T_0 = exposures[cid].get((k, (0,)), 0.0)
            n_1 = counts[cid].get((k, l, (1,)), 0)
            T_1 = exposures[cid].get((k, (1,)), 0.0)
            
            th_est, th_se, method = estimate_theta_single_parent_robust(n_0, T_0, n_1, T_1)
            
            est_results.append({
                'param_type': 'theta',
                'cid': cid,
                'ntype': node_types[cid],
                'label': f"{parent}->{cid}_theta",
                'true': true_th,
                'est': th_est,
                'se': th_se,
                'method': method
            })
        else:
            # Multi-parent node
            counts_kl = {}
            exposures_k = {}
            for config in exposures[cid]:
                if config[0] == k:
                    exposures_k[config[1]] = exposures[cid][config]
            for config in counts[cid]:
                if config[0] == k and config[1] == l:
                    counts_kl[config[2]] = counts[cid][config]
                    
            for p_idx, parent in enumerate(parents):
                true_th = Theta_true[(parent, cid)][0, 1, 0, k, l]
                
                try:
                    theta_hat, theta_se, _Q_hat, _Q_se = estimate_theta_multi_parent(
                        counts_kl, exposures_k, n_parents, k, l, regularization='firth'
                    )
                    th_est = theta_hat[p_idx]
                    th_se = theta_se[p_idx]
                    method = 'firth'
                except Exception:
                    th_est = 0.0
                    th_se = 1.0
                    method = 'fail'
                    
                est_results.append({
                    'param_type': 'theta',
                    'cid': cid,
                    'ntype': node_types[cid],
                    'label': f"{parent}->{cid}_theta",
                    'true': true_th,
                    'est': th_est,
                    'se': th_se,
                    'method': method
                })
                
    df_est = pd.DataFrame(est_results)
    
    # Save CSV
    csv_path = output_dir / "large_scale_estimation_results.csv"
    df_est.to_csv(csv_path, index=False)
    print(f"  - Detailed fitted parameter dataset saved to: {csv_path}")
    
    # Compute relative errors
    q_df = df_est[df_est['param_type'] == 'Q']
    th_df = df_est[df_est['param_type'] == 'theta']
    
    q_rmse = np.sqrt(np.mean((q_df['est'] - q_df['true'])**2))
    th_rmse = np.sqrt(np.mean((th_df['est'] - th_df['true'])**2))
    
    print(f"  - Q parameter estimation RMSE:     {q_rmse:.6f}")
    print(f"  - Theta parameter estimation RMSE: {th_rmse:.6f}")
    
    # --- 5. COMPUTE BEHAVIORAL METRICS ---
    print("\n[Step 6] Extracting reliability and cascade stats...")
    
    # Overall availability per component type
    rep_comp_avail_by_type = {'GEN': [], 'BUS': [], 'XFMR': [], 'LOAD': []}
    
    for traj in trajectories:
        for cid, ntype in node_types.items():
            avail = traj.component_availability(cid, {0})
            rep_comp_avail_by_type[ntype].append(avail)
            
    mean_comp_avail_by_type = {
        ntype: np.mean(vals) for ntype, vals in rep_comp_avail_by_type.items()
    }
    
    # System availabilities
    series_sys_avail = []
    for traj in trajectories:
        # Product of all component availabilities
        avails = [traj.component_availability(cid, {0}) for cid in node_types]
        series_sys_avail.append(np.prod(avails))
        
    mean_series_sys = np.mean(series_sys_avail)
    mean_loads_served = np.mean(integrated_load_served)
    
    # Cascade episodes sizes and depths
    all_cascade_sizes = []
    all_cascade_depths = []
    
    for traj in trajectories:
        c_sizes, c_depths = analyze_cascades(traj, net, window_days=2.0)
        all_cascade_sizes.extend(c_sizes)
        all_cascade_depths.extend(c_depths)
        
    # --- 6. PRINT REPORTS & GENERATE PLOTS ---
    
    # Detailed text report
    report_path = output_dir / "large_scale_case_study_report.txt"
    with open(report_path, "w") as f:
        f.write("=" * 90 + "\n")
        f.write("            GS-CTMC STUDY C: LARGE-SCALE reliability case STUDY REPORT\n")
        f.write("=" * 90 + "\n\n")
        f.write(f"Topology:         55-node Power Grid Network\n")
        f.write(f"Replications (M): {args.datasets}\n")
        f.write(f"Horizon T:        {args.T_max} days\n")
        f.write(f"Warm-up:          {args.warmup} days\n\n")
        
        f.write("-" * 90 + "\n")
        f.write("1. AVAILABILITY ANALYSIS\n")
        f.write("-" * 90 + "\n")
        f.write(f"System Availability (Series Approximation): {mean_series_sys:.6%}\n")
        f.write(f"System Availability (Loads Served Index):    {mean_loads_served:.6%}\n\n")
        
        f.write("Mean Availability by Component Type:\n")
        for ntype, val in mean_comp_avail_by_type.items():
            f.write(f"  - {ntype:5s}: {val:.6%}\n")
        f.write("\n")
        
        f.write("-" * 90 + "\n")
        f.write("2. CASCADE ANALYSIS\n")
        f.write("-" * 90 + "\n")
        f.write(f"Total Detected Cascading Outage Episodes: {len(all_cascade_sizes)}\n")
        if all_cascade_sizes:
            f.write(f"Mean Cascade Size (failed components):   {np.mean(all_cascade_sizes):.2f}\n")
            f.write(f"Max Cascade Size:                       {np.max(all_cascade_sizes)}\n")
            f.write(f"Mean Outage Propagation Depth (DAG):    {np.mean(all_cascade_depths):.2f}\n")
            f.write(f"Max Outage Propagation Depth:           {np.max(all_cascade_depths)}\n")
        else:
            f.write("No cascading outage episodes detected.\n")
        f.write("\n")
        
        f.write("-" * 90 + "\n")
        f.write("3. ESTIMATOR CONVERGENCE\n")
        f.write("-" * 90 + "\n")
        f.write(f"Baseline Q off-diagonal RMSE: {q_rmse:.6f}\n")
        f.write(f"Coupling theta weight RMSE:   {th_rmse:.6f}\n")
        
    print(f"  - Tabular report successfully written to: {report_path}")
    
    # Plot 1: Cascade Distributions
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    if all_cascade_sizes:
        sizes, counts_s = np.unique(all_cascade_sizes, return_counts=True)
        ax1.bar(sizes, counts_s / counts_s.sum(), color='darkorange', edgecolor='black')
        ax1.set_xlabel("Cascade Size (Failed Components)")
        ax1.set_ylabel("Probability")
        ax1.set_title("Probability Distribution of Cascade Size")
        ax1.set_xticks(sizes)
        
        depths, counts_d = np.unique(all_cascade_depths, return_counts=True)
        ax2.bar(depths, counts_d / counts_d.sum(), color='royalblue', edgecolor='black')
        ax2.set_xlabel("Cascade Propagation Depth (DAG Path Length)")
        ax2.set_ylabel("Probability")
        ax2.set_title("Probability Distribution of Cascade Depth")
        ax2.set_xticks(depths)
    else:
        ax1.text(0.5, 0.5, 'No cascades detected', ha='center', va='center')
        ax2.text(0.5, 0.5, 'No cascades detected', ha='center', va='center')
        
    plt.tight_layout()
    plot_cascade_path = output_dir / "large_scale_cascade_distribution.png"
    plt.savefig(plot_cascade_path, dpi=200)
    plt.close()
    print(f"  - Outage cascade distributions plot saved to: {plot_cascade_path}")
    
    # Plot 2: Availability by component type
    fig, ax = plt.subplots(figsize=(6, 4))
    types = list(mean_comp_avail_by_type.keys())
    avails = list(mean_comp_avail_by_type.values())
    ax.bar(types, avails, color=['gold', 'lightblue', 'lightgreen', 'tomato'], edgecolor='black', width=0.6)
    ax.set_ylabel("Time-Average Availability")
    ax.set_title("Steady-State Availability by Asset Class")
    ax.set_ylim([0.8, 1.02])
    for idx, val in enumerate(avails):
        ax.text(idx, val + 0.005, f"{val:.2%}", ha='center', fontweight='bold')
    plt.tight_layout()
    plot_avail_path = output_dir / "large_scale_availability_by_type.png"
    plt.savefig(plot_avail_path, dpi=200)
    plt.close()
    print(f"  - Availability by asset class plot saved to: {plot_avail_path}")
    
    print("\n" + "=" * 75)
    print("SUCCESS: Study C completed successfully!")
    print("Large-scale reliability data and figures saved to: {}".format(output_dir))
    print("=" * 75)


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
    parser = argparse.ArgumentParser(description="GS-CTMC Large-Scale Reliability Case Study")
    # Defaults match Section 7's reported case study exactly (M=5, T=2000,
    # warmup=200, seed=303): plain `python run_study_large_scale.py` with no
    # args reproduces the paper's cited numbers (Q RMSE 0.0569, theta RMSE
    # 0.8312, 25 cascading episodes, mean size 2.04) bit-for-bit. Pass
    # larger --datasets/--T_max for a more thorough (but paper-divergent) run.
    parser.add_argument("--T_max", type=float, default=2000.0,
                        help="Simulation time horizon T per replication (default: 2000.0)")
    parser.add_argument("--warmup", type=float, default=200.0,
                        help="Transient warm-up days to discard (default: 200.0)")
    parser.add_argument("--datasets", type=int, default=5,
                        help="Number of independent simulation replications M (default: 5)")
    parser.add_argument("--seed", type=int, default=303,
                        help="Master RNG seed (default: 303)")
    parser.add_argument("--output_dir", type=str, default="output",
                        help="Output directory for CSV, reports, and plots (default: 'output')")
                        
    args = parser.parse_args()
    run_large_scale_study(args)

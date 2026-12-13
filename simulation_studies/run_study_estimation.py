"""
Study B: Parameter-Estimation Accuracy
Evaluates how well the GS-CTMC estimation procedures (baseline Q MLE,
single-parent theta MLE, multi-parent IRLS/Firth, and MAP) recover
known parameters from simulated data, across volatility regimes and horizons.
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
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

# Ensure package is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))


from ctmc_network.core.network import Network
from ctmc_network.core.component import Component
from ctmc_network.simulation.gillespie import simulate_gillespie
from ctmc_network.estimation.data_prep import compute_exposures_and_counts
from ctmc_network.estimation.q_estimator import estimate_Q_mle
from ctmc_network.estimation.theta_estimator import estimate_theta_multi_parent

# --- 1. DEFINITION OF TRUTH MODELS ---

def get_truth_model_B1():
    """Model B1: 5-component example from the paper (G1, T1, S1, L1, L2)."""
    Q_list_true = {
        'G1': np.array([[-0.100, 0.100], [1.000, -1.000]]),
        'T1': np.array([[-0.064, 0.064], [1.000, -1.000]]),
        'S1': np.array([[-0.050, 0.050], [1.000, -1.000]]),
        'L1': np.array([[-0.050, 0.050], [1.000, -1.000]]),
        'L2': np.array([[-0.062, 0.062], [1.000, -1.000]]),
    }
    
    Theta_dict_true = {}
    
    # G1 -> T1: theta = 0.40
    theta_G1_T1 = np.zeros((2, 2, 2, 2, 2))
    theta_G1_T1[0, 1, :, 0, 1] = 0.40
    Theta_dict_true[("G1", "T1")] = theta_G1_T1
    
    # T1 -> S1: theta = 0.60
    theta_T1_S1 = np.zeros((2, 2, 2, 2, 2))
    theta_T1_S1[0, 1, :, 0, 1] = 0.60
    Theta_dict_true[("T1", "S1")] = theta_T1_S1
    
    # G1 -> L1: theta = 0.35
    theta_G1_L1 = np.zeros((2, 2, 2, 2, 2))
    theta_G1_L1[0, 1, :, 0, 1] = 0.35
    Theta_dict_true[("G1", "L1")] = theta_G1_L1
    
    # S1 -> L2: theta = 0.50
    theta_S1_L2 = np.zeros((2, 2, 2, 2, 2))
    theta_S1_L2[0, 1, :, 0, 1] = 0.50
    Theta_dict_true[("S1", "L2")] = theta_S1_L2
    
    graph = [("G1", "T1"), ("T1", "S1"), ("G1", "L1"), ("S1", "L2")]
    structure_function = 'series'
    
    return Q_list_true, Theta_dict_true, graph, structure_function


def get_truth_model_B2():
    """Model B2: 3-node sparse chain C1 -> C2 -> C3 (medium volatility)."""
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
    structure_function = 'series'
    
    return Q_list_true, Theta_dict_true, graph, structure_function


def get_truth_model_B3():
    """Model B3: 6-node medium density with multi-parent nodes (medium volatility)."""
    Q_list_true = {
        'C1': np.array([[-0.05, 0.05], [0.8, -0.8]]),
        'C2': np.array([[-0.04, 0.04], [0.6, -0.6]]),
        'C3': np.array([[-0.06, 0.06], [0.7, -0.7]]),
        'C4': np.array([[-0.03, 0.03], [0.5, -0.5]]),
        'C5': np.array([[-0.05, 0.05], [0.6, -0.6]]),
        'C6': np.array([[-0.04, 0.04], [0.5, -0.5]]),
    }
    
    Theta_dict_true = {}
    
    # C1 -> C2: theta = 0.40
    theta_1_2 = np.zeros((2, 2, 2, 2, 2))
    theta_1_2[0, 1, :, 0, 1] = 0.40
    Theta_dict_true[("C1", "C2")] = theta_1_2
    
    # C1 -> C3: theta = 0.50
    theta_1_3 = np.zeros((2, 2, 2, 2, 2))
    theta_1_3[0, 1, :, 0, 1] = 0.50
    Theta_dict_true[("C1", "C3")] = theta_1_3
    
    # C2 -> C4: theta = 0.30
    theta_2_4 = np.zeros((2, 2, 2, 2, 2))
    theta_2_4[0, 1, :, 0, 1] = 0.30
    Theta_dict_true[("C2", "C4")] = theta_2_4
    
    # C3 -> C4: theta = 0.60
    theta_3_4 = np.zeros((2, 2, 2, 2, 2))
    theta_3_4[0, 1, :, 0, 1] = 0.60
    Theta_dict_true[("C3", "C4")] = theta_3_4
    
    # C2 -> C5: theta = 0.40
    theta_2_5 = np.zeros((2, 2, 2, 2, 2))
    theta_2_5[0, 1, :, 0, 1] = 0.40
    Theta_dict_true[("C2", "C5")] = theta_2_5
    
    # C4 -> C5: theta = 0.50
    theta_4_5 = np.zeros((2, 2, 2, 2, 2))
    theta_4_5[0, 1, :, 0, 1] = 0.50
    Theta_dict_true[("C4", "C5")] = theta_4_5
    
    # C3 -> C6: theta = 0.30
    theta_3_6 = np.zeros((2, 2, 2, 2, 2))
    theta_3_6[0, 1, :, 0, 1] = 0.30
    Theta_dict_true[("C3", "C6")] = theta_3_6
    
    # C5 -> C6: theta = 0.70
    theta_5_6 = np.zeros((2, 2, 2, 2, 2))
    theta_5_6[0, 1, :, 0, 1] = 0.70
    Theta_dict_true[("C5", "C6")] = theta_5_6
    
    graph = [
        ("C1", "C2"), ("C1", "C3"),
        ("C2", "C4"), ("C3", "C4"),
        ("C2", "C5"), ("C4", "C5"),
        ("C3", "C6"), ("C5", "C6")
    ]
    structure_function = 'series'
    
    return Q_list_true, Theta_dict_true, graph, structure_function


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


# --- 2. ROBUST ESTIMATION IMPLEMENTATIONS ---

def estimate_theta_single_parent_robust(
    n_0: int, T_0: float,
    n_1: int, T_1: float,
    prior_mean: float = 0.0,
    prior_std: float = 1.0,
) -> Tuple[float, float, str]:
    """
    Robust single-parent theta estimator.
    If n_0 > 0 and n_1 > 0, use standard closed-form MLE.
    Otherwise (separation), fall back to Bayesian MAP.
    """
    if T_0 <= 0.0 or T_1 <= 0.0:
        return 0.0, prior_std, "no_exposure"
        
    if n_0 > 0 and n_1 > 0:
        lambda_0 = n_0 / T_0
        lambda_1 = n_1 / T_1
        theta_hat = np.log(lambda_1 / lambda_0)
        se = np.sqrt(1.0 / n_1 + 1.0 / n_0)
        return theta_hat, se, "mle"
            
    # Fallback to MAP
    lambda_0 = (n_0 + 0.5) / T_0
    
    from scipy.optimize import minimize_scalar
    def neg_log_post(theta):
        return -(n_1 * theta - T_1 * lambda_0 * np.exp(theta) - 0.5 * ((theta - prior_mean) / prior_std) ** 2)
        
    res = minimize_scalar(neg_log_post, bounds=(-10.0, 10.0), method='bounded')
    theta_map = float(res.x)
    
    post_precision = T_1 * lambda_0 * np.exp(theta_map) + 1.0 / (prior_std ** 2)
    post_std = 1.0 / np.sqrt(post_precision)
    
    return theta_map, post_std, "map"


# --- 3. EXPERIMENT PIPELINE ---

def run_estimation_study(args):
    print("=" * 70)
    print("     GS-CTMC STUDY B: PARAMETER-ESTIMATION ACCURACY")
    print("=" * 70)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    models = {
        'B1_5comp': get_truth_model_B1(),
        'B2_3node': get_truth_model_B2(),
        'B3_6node': get_truth_model_B3()
    }
    
    horizons = [int(h) for h in args.horizons.split(",")]
    M = args.datasets
    
    all_results = []
    
    # Deactivate RuntimeWarnings or statsmodels alerts to keep output clean
    warnings.simplefilter('ignore')
    
    for model_name, (Q_list_true, Theta_dict_true, graph, sf) in models.items():
        print(f"\n[Model: {model_name}]")
        net = build_network_from_truth(Q_list_true, Theta_dict_true, graph)
        
        for T in horizons:
            print(f"  Simulating M={M} datasets for T={T}...")
            
            # Simulate and parse datasets
            for m in range(M):
                rep_seed = args.seed + (T * 1000) + m
                
                # Simulate trajectory
                traj = simulate_gillespie(
                    net,
                    T_max=T,
                    warmup=args.warmup,
                    seed=rep_seed,
                    max_events=500_000
                )
                
                # Compute exposures and counts from this single trajectory
                exposures, counts = compute_exposures_and_counts(net, [traj])
                
                # A. Estimate baseline Q off-diagonals (Poisson MLE)
                for cid, comp in net.components.items():
                    parents = net.parents[cid]
                    n_parents = len(parents)
                    # Baseline is when all parents are inactive (tuple of 0s)
                    zero_config = tuple([0] * n_parents)
                    
                    for k in range(comp.n_states):
                        for l in range(comp.n_states):
                            if k == l:
                                continue
                            
                            # True rate
                            q_true = Q_list_true[cid][k, l]
                            
                            # Exposure & count in uncoupled regime
                            T_k_uncoupled = exposures[cid].get((k, zero_config), 0.0)
                            n_kl_uncoupled = counts[cid].get((k, l, zero_config), 0)
                            
                            if T_k_uncoupled > 0:
                                q_est = n_kl_uncoupled / T_k_uncoupled
                                q_se = np.sqrt(q_est / T_k_uncoupled) if q_est > 0 else (1.0 / T_k_uncoupled)
                            else:
                                q_est = 0.0
                                q_se = 1.0
                                
                            all_results.append({
                                'model': model_name,
                                'T': T,
                                'dataset_idx': m,
                                'param_type': 'Q',
                                'param_label': f"{cid}_Q_{k}{l}",
                                'true_val': q_true,
                                'est_val': q_est,
                                'se_theory': q_se,
                                'method': 'mle'
                            })
                            
                # B. Estimate theta values
                for cid, comp in net.components.items():
                    parents = net.parents[cid]
                    n_parents = len(parents)
                    if n_parents == 0:
                        continue
                        
                    for k in range(comp.n_states):
                        for l in range(comp.n_states):
                            if k == l:
                                continue
                                
                            # We only care about failure-inducing slice (0 -> 1) of target component
                            if not (k == 0 and l == 1):
                                continue
                                
                            if n_parents == 1:
                                parent = parents[0]
                                true_theta = Theta_dict_true[(parent, cid)][0, 1, 0, k, l]
                                
                                # Counts and exposures for parent active (1,) vs inactive (0,)
                                n_0 = counts[cid].get((k, l, (0,)), 0)
                                T_0 = exposures[cid].get((k, (0,)), 0.0)
                                n_1 = counts[cid].get((k, l, (1,)), 0)
                                T_1 = exposures[cid].get((k, (1,)), 0.0)
                                
                                th_est, th_se, method = estimate_theta_single_parent_robust(n_0, T_0, n_1, T_1)
                                
                                all_results.append({
                                    'model': model_name,
                                    'T': T,
                                    'dataset_idx': m,
                                    'param_type': 'theta',
                                    'param_label': f"{parent}->{cid}_theta",
                                    'true_val': true_theta,
                                    'est_val': th_est,
                                    'se_theory': th_se,
                                    'method': method
                                })
                                
                            else:
                                # Multi-parent estimation
                                # Build config-level counts and exposures
                                counts_kl = {}
                                exposures_k = {}
                                
                                for p_idx in range(n_parents):
                                    parent = parents[p_idx]
                                    true_theta = Theta_dict_true[(parent, cid)][0, 1, 0, k, l]
                                    
                                    # Collect for regression
                                    for config in exposures[cid]:
                                        if config[0] == k:
                                            exposures_k[config[1]] = exposures[cid][config]
                                            
                                    for config in counts[cid]:
                                        if config[0] == k and config[1] == l:
                                            counts_kl[config[2]] = counts[cid][config]
                                            
                                    # Run multi-parent IRLS with Firth penalty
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
                                        
                                    all_results.append({
                                        'model': model_name,
                                        'T': T,
                                        'dataset_idx': m,
                                        'param_type': 'theta',
                                        'param_label': f"{parent}->{cid}_theta",
                                        'true_val': true_theta,
                                        'est_val': th_est,
                                        'se_theory': th_se,
                                        'method': method
                                    })
                                    
    # Convert to DataFrame
    df = pd.DataFrame(all_results)
    csv_path = output_dir / "parameter_estimation_raw_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nRaw simulation estimation records saved to: {csv_path}")
    
    # --- 4. AGGREGATE METRICS COMPUTATION ---
    print("\n[Step 4] Aggregating parameter estimation accuracy diagnostics...")
    
    aggregated_stats = []
    
    for (model_name, T, param_label), sub_df in df.groupby(['model', 'T', 'param_label']):
        true_val = sub_df['true_val'].iloc[0]
        param_type = sub_df['param_type'].iloc[0]
        
        estimates = sub_df['est_val'].values
        se_theories = sub_df['se_theory'].values
        
        # Calculate statistics
        mean_est = np.mean(estimates)
        bias = mean_est - true_val
        rmse = np.sqrt(np.mean((estimates - true_val) ** 2))
        emp_sd = np.std(estimates, ddof=1) if len(estimates) > 1 else 0.0
        mean_se = np.mean(se_theories)
        
        # 95% Confidence Interval coverage
        ci_low = estimates - 1.96 * se_theories
        ci_high = estimates + 1.96 * se_theories
        coverage = np.mean((true_val >= ci_low) & (true_val <= ci_high))
        
        # Flags
        map_frac = np.mean(sub_df['method'] == 'map')
        firth_frac = np.mean(sub_df['method'] == 'firth')
        
        aggregated_stats.append({
            'model': model_name,
            'T': T,
            'param_type': param_type,
            'param_label': param_label,
            'true_val': true_val,
            'mean_est': mean_est,
            'bias': bias,
            'rmse': rmse,
            'emp_sd': emp_sd,
            'mean_se': mean_se,
            'coverage': coverage,
            'map_fraction': map_frac,
            'firth_fraction': firth_frac
        })
        
    df_agg = pd.DataFrame(aggregated_stats)
    agg_csv = output_dir / "parameter_estimation_summary.csv"
    df_agg.to_csv(agg_csv, index=False)
    print(f"Summary metrics saved to: {agg_csv}")
    
    # --- 5. PRINT SUMMARY TABLES & GENERATE PLOTS ---
    
    # Generate pretty report
    report_path = output_dir / "parameter_estimation_study_report.txt"
    with open(report_path, "w") as f:
        f.write("=" * 90 + "\n")
        f.write("            GS-CTMC PARAMETER-ESTIMATION ACCURACY STUDY REPORT\n")
        f.write("=" * 90 + "\n\n")
        f.write(f"Replications (M): {M}\n")
        f.write(f"Warm-up:          {args.warmup} days\n")
        f.write(f"Horizons (T):     {horizons} days\n\n")
        
        for model_name in models:
            f.write("=" * 90 + "\n")
            f.write(f" MODEL: {model_name}\n")
            f.write("=" * 90 + "\n")
            
            sub_agg = df_agg[df_agg['model'] == model_name]
            # Order logically
            sub_agg = sub_agg.sort_values(by=['param_type', 'param_label', 'T'])
            
            # Print tabular formatted metrics
            cols_to_print = [
                'T', 'param_label', 'true_val', 'mean_est', 'bias', 'rmse', 'emp_sd', 'mean_se', 'coverage'
            ]
            f.write(sub_agg[cols_to_print].to_string(index=False, formatters={
                'true_val': '{:,.4f}'.format,
                'mean_est': '{:,.4f}'.format,
                'bias': '{:,.4f}'.format,
                'rmse': '{:,.4f}'.format,
                'emp_sd': '{:,.4f}'.format,
                'mean_se': '{:,.4f}'.format,
                'coverage': '{:.1%}'.format
            }))
            f.write("\n\n")
            
    print(f"Detailed estimation analysis report written to: {report_path}")
    
    # Plot 1: Boxplots of estimates vs true values for representative parameters
    print("\n[Step 5] Creating visual diagnostic figures...")
    
    # Find a few representative parameters to plot
    rep_params = df_agg[df_agg['param_type'] == 'theta']['param_label'].unique()
    if len(rep_params) > 0:
        fig, axes = plt.subplots(len(rep_params), len(horizons), figsize=(12, 3 * len(rep_params)), sharey=False, squeeze=False)
            
        for i, param in enumerate(rep_params):
            true_v = df_agg[df_agg['param_label'] == param]['true_val'].iloc[0]
            for j, T in enumerate(horizons):
                ax = axes[i, j]
                sub_df = df[(df['param_label'] == param) & (df['T'] == T)]
                ax.boxplot(sub_df['est_val'].values)
                ax.axhline(true_v, color='red', linestyle='--', label=f'True={true_v:.2f}')
                ax.set_title(f"{param} (T={T})")
                ax.set_xticks([])
                if j == 0:
                    ax.set_ylabel("Estimate")
                ax.legend(loc='best')
                
        plt.tight_layout()
        boxplot_path = output_dir / "estimation_study_boxplots.png"
        plt.savefig(boxplot_path, dpi=200)
        plt.close()
        print(f"  - Parameter estimate distributions saved to: {boxplot_path}")
        
    # Plot 2: Empirical SD vs Mean Theoretical SE across horizons T
    fig, ax = plt.subplots(figsize=(8, 5))
    for param in df_agg['param_label'].unique():
        sub_agg = df_agg[df_agg['param_label'] == param].sort_values(by='T')
        ts = sub_agg['T'].values
        sds = sub_agg['emp_sd'].values
        ses = sub_agg['mean_se'].values
        
        # Plot SD
        ax.plot(ts, sds, marker='o', label=f"{param} (Empirical SD)")
        # Plot SE (dashed)
        ax.plot(ts, ses, marker='x', linestyle='--', label=f"{param} (Mean Theoretical SE)")
        
    ax.set_xlabel("Horizon T (days)")
    ax.set_ylabel("Standard Error / Standard Deviation")
    ax.set_title("Empirical Standard Deviation vs Theoretical Standard Error over T")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plot_se_sd_path = output_dir / "estimation_study_se_vs_sd.png"
    plt.savefig(plot_se_sd_path, dpi=200)
    plt.close()
    print(f"  - SD vs SE asymptotic comparison plot saved to: {plot_se_sd_path}")
    
    print("\n" + "=" * 70)
    print("SUCCESS: Study B completed successfully!")
    print("Aggregate summaries and diagnostics are saved in 'output/' directory.")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GS-CTMC Study B: Parameter-Estimation Accuracy")
    parser.add_argument("--horizons", type=str, default="500,1000,2000",
                        help="Comma-separated list of observation horizons (default: '500,1000,2000')")
    parser.add_argument("--datasets", type=int, default=100,
                        help="Number of independent datasets M per scenario (default: 100)")
    parser.add_argument("--warmup", type=float, default=50.0,
                        help="Warm-up days to discard from trajectory (default: 50.0)")
    parser.add_argument("--seed", type=int, default=101,
                        help="Master RNG seed (default: 101)")
    parser.add_argument("--output_dir", type=str, default="output",
                        help="Output directory for reports and figures (default: 'output')")
                        
    args = parser.parse_args()
    run_estimation_study(args)

"""
Complete experiment runner: produces all paper results.

Run this script to generate:
    - Table 2: Independent vs. dependent availability comparison
    - Table 3: Cascade rates per 100 days (4 model edges ONLY)
    - Figure 1: Network topology (NetworkX)
    - Figure 2: Sample trajectory (single run)
    - Figure 3: Availability comparison bar chart
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import poisson
from ctmc_network.experiments.five_component import (
    build_five_component_network,
    compute_independent_availability,
    WARMUP_DAYS,
    VALID_EDGES,
    CASCADE_DETECTION_WINDOW,
)
from ctmc_network.simulation.batch import run_batch
from ctmc_network.simulation.gillespie import simulate_gillespie
from ctmc_network.visualization.network_plot import plot_network
from ctmc_network.visualization.trajectory_plot import plot_trajectory
from ctmc_network.visualization.results_plot import plot_availability_comparison

OUTPUT_DIR = Path('output/figures')
PAPER_DIR = Path('paper/figures')
RESULTS_DIR = Path('output/results')


def run_all_experiments(
    n_replications: int = 10_000,
    T_max: float = 1_000.0,
    n_workers: int = 4,
    seed: int = 42,
    warmup: float = WARMUP_DAYS,
):
    """
    Run complete set of experiments for the paper.

    Parameters
    ----------
    n_replications : int   Monte Carlo replications (10,000 for paper)
    T_max : float          Simulation horizon in days
    n_workers : int        Parallel workers
    seed : int             Base RNG seed
    warmup : float         Warm-up period in days (default: WARMUP_DAYS=50)
                           Availability statistics are accumulated over
                           [warmup, T_max] only. See five_component.WARMUP_DAYS
                           for justification.
    """
    print(f"Runtime: Python {sys.version}, NumPy {np.__version__}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("EXPERIMENT 1: Independent model baseline")
    print("=" * 60)
    indep_avail = compute_independent_availability()
    indep_sys = np.prod(list(indep_avail.values()))
    print(f"Independent component availabilities:")
    for cid, a in indep_avail.items():
        print(f"  {cid}: {a:.4f}")
    print(f"Independent system availability: {indep_sys:.4f}")

    print("\n" + "=" * 60)
    print(f"EXPERIMENT 2: Dependent model Monte Carlo")
    print(f"  N={n_replications:,}, T_max={T_max:.0f} days, warmup={warmup:.0f} days")
    print(f"  Statistics window: [{warmup:.0f}, {T_max:.0f}] days")
    print(f"  Valid cascade edges: {sorted(VALID_EDGES)}")
    print("=" * 60)

    net_dep = build_five_component_network(use_dependencies=True)
    results_dep = run_batch(
        net_dep,
        T_max=T_max,
        n_replications=n_replications,
        n_workers=n_workers,
        base_seed=seed,
        warmup=warmup,
        valid_edges=VALID_EDGES,
    )

    print(f"\nDependent system availability: "
          f"{results_dep['system_avail_mean']:.4f} "
          f"95% CI [{results_dep['system_avail_ci95'][0]:.4f}, "
          f"{results_dep['system_avail_ci95'][1]:.4f}]")
    for cid in net_dep.components:
        mu = results_dep['component_avail_mean'][cid]
        ci = results_dep['component_avail_ci95'][cid]
        delta = mu - indep_avail[cid]
        print(f"  {cid}: {mu:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]  Delta A={delta:+.4f}")

    print("\n" + "=" * 60)
    print("EXPERIMENT 3: Single trajectory for Figure 3")
    print("=" * 60)
    net_single = build_five_component_network(use_dependencies=True)
    traj = simulate_gillespie(net_single, T_max=200.0, warmup=warmup, seed=seed)
    print(f"Trajectory: {len(traj.events)-1} events over 200 days "
          f"(stats from day {warmup:.0f})")

    print("\n" + "=" * 60)
    print("FIGURE GENERATION")
    print("=" * 60)

    # Figure 1: Network topology
    plot_network(net_dep, save_path=OUTPUT_DIR / 'fig1_network.png')
    plot_network(net_dep, save_path=PAPER_DIR / 'fig1_network.png')
    print("Figure 1 saved: fig1_network.png")

    # Figure 2: Availability comparison (renamed from fig3)
    plot_availability_comparison(
        indep_avail=indep_avail,
        dep_avail=results_dep['component_avail_mean'],
        dep_ci=results_dep['component_avail_ci95'],
        indep_sys=indep_sys,
        dep_sys=results_dep['system_avail_mean'],
        dep_sys_ci=results_dep['system_avail_ci95'],
        save_path=OUTPUT_DIR / 'fig2_availability.png',
    )
    plot_availability_comparison(
        indep_avail=indep_avail,
        dep_avail=results_dep['component_avail_mean'],
        dep_ci=results_dep['component_avail_ci95'],
        indep_sys=indep_sys,
        dep_sys=results_dep['system_avail_mean'],
        dep_sys_ci=results_dep['system_avail_ci95'],
        save_path=PAPER_DIR / 'fig2_availability.png',
    )
    print("Figure 2 saved: fig2_availability.png")

    # Figure 3: Sample trajectory (renamed from fig2)
    plot_trajectory(traj, save_path=OUTPUT_DIR / 'fig3_trajectory.png')
    plot_trajectory(traj, save_path=PAPER_DIR / 'fig3_trajectory.png')
    print("Figure 3 saved: fig3_trajectory.png")

    # Save Table 2: availability results
    results_df = pd.DataFrame({
        'Component': list(indep_avail.keys()) + ['SYSTEM'],
        'Independent_Avail': list(indep_avail.values()) + [indep_sys],
        'Dependent_Avail': (
            [results_dep['component_avail_mean'][cid] for cid in indep_avail]
            + [results_dep['system_avail_mean']]
        ),
        'CI_Lower': (
            [results_dep['component_avail_ci95'][cid][0] for cid in indep_avail]
            + [results_dep['system_avail_ci95'][0]]
        ),
        'CI_Upper': (
            [results_dep['component_avail_ci95'][cid][1] for cid in indep_avail]
            + [results_dep['system_avail_ci95'][1]]
        ),
        'Delta_A': (
            [results_dep['component_avail_mean'][cid] - indep_avail[cid] for cid in indep_avail]
            + [results_dep['system_avail_mean'] - indep_sys]
        ),
    })
    results_df.to_csv(RESULTS_DIR / 'table2_availability.csv', index=False)
    print("Results saved: table2_availability.csv")

    # Save Table 3: cascade rates — model edges ONLY (with 95% CIs)
    total_days = n_replications * (T_max - warmup)
    cascade_rows = []
    physical_descriptions = {
        ('G1', 'T1'): 'Generator voltage stress on transformer',
        ('G1', 'L1'): 'Generator voltage stress on feeder L1',
        ('T1', 'S1'): 'Transformer overload to substation bus',
        ('S1', 'L2'): 'Substation bus failure to downstream load',
    }
    for edge in sorted(VALID_EDGES):
        rate = results_dep['cascade_rate_per_100_days'].get(edge, 0.0)
        
        # Count total events across all replications
        total_count = sum(
            1 for r in results_dep['raw_results']
            for c in r['cascades']
            if c['source_id'] == edge[0] and c['target_id'] == edge[1]
        )
        
        # Exact Poisson CI
        lower, upper = poisson.interval(0.95, total_count)
        lower_rate = (lower / total_days) * 100
        upper_rate = (upper / total_days) * 100
        
        cascade_rows.append({
            'Source': edge[0],
            'Target': edge[1],
            'Rate_per_100_days': round(rate, 3),
            'Lower_95_CI': round(lower_rate, 3),
            'Upper_95_CI': round(upper_rate, 3),
            'Delta_t_window_days': CASCADE_DETECTION_WINDOW,
            'Physical_mechanism': physical_descriptions.get(edge, ''),
        })
    cascade_df = pd.DataFrame(cascade_rows)
    cascade_df.to_csv(RESULTS_DIR / 'table3_cascades.csv', index=False)
    print("Results saved: table3_cascades.csv")
    print(f"\nNote: Table 3 reports {len(cascade_rows)} model edges only.")
    print("Co-failure correlations along indirect paths are NOT reported.")

    return results_dep


if __name__ == '__main__':
    run_all_experiments()


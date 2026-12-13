"""
Study D: CTBN ablation - does the enriched state space matter empirically?

Every estimator in ctmc_network.estimation, before enriched_estimator.py,
fits theta as a function of a parent's *current* state only:
`a = 1 if states[p] in trigger_states else 0`. That is exactly the
representational restriction of a standard continuous-time Bayesian
network (CTBN) conditional intensity matrix (CIM) - see the paper's
"Continuous-Time Bayesian Networks" related-work subsection, which
argues this restriction is real but only theoretically (no experiment
shows it changing an actual estimate).

This script constructs a scenario where the ground truth genuinely
depends on the parent's *previous* state - a 3-state parent (Healthy ->
Degraded -> Failed) that can reach "Failed" via two different pathways
(direct catastrophic failure from Healthy, or gradual failure via
Degraded), each carrying a different true downstream coupling strength -
and compares:

  (a) the COLLAPSED estimate: estimate_theta_single_parent fit on the
      current-state-only activation indicator (the CTBN-equivalent
      special case every other estimator in this package uses), and
  (b) the ENRICHED estimate: estimate_theta_by_previous_state, which
      stratifies by the parent's previous state before fitting.

on the SAME simulated data, and reports how far each is from the true
per-pathway coupling strength. If (a) is measurably and non-shrinkingly
biased away from both true values while (b) recovers both, that is
direct empirical evidence - not just a representational argument - that
event-triggered coupling is not reducible to a standard CIM.
"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from ctmc_network.core.component import Component
from ctmc_network.core.network import Network
from ctmc_network.simulation.gillespie import simulate_gillespie
from ctmc_network.estimation.data_prep import compute_exposures_and_counts
from ctmc_network.estimation.theta_estimator import estimate_theta_single_parent
from ctmc_network.estimation.enriched_estimator import (
    compute_exposures_and_counts_by_prev_state,
    estimate_theta_by_previous_state,
)

# Parent P: 0=Healthy, 1=Degraded, 2=Failed. trigger_states={2}: P only
# influences C once fully Failed, regardless of which path got it there.
Q_P = np.array([
    [-0.07, 0.05, 0.02],   # Healthy -> {Degraded, Failed(direct)}
    [0.30, -0.45, 0.15],   # Degraded -> {Healthy(recover), Failed}
    [1.00, 0.00, -1.00],   # Failed -> Healthy (repair)
])
# Child C: 0=Working, 1=Failed.
Q_C = np.array([[-0.1, 0.1], [1.0, -1.0]])

THETA_CATASTROPHIC = 2.5   # src_prev=0 (Healthy)  -> curr=2 (Failed): sudden, no warning
THETA_GRADUAL = 0.3        # src_prev=1 (Degraded) -> curr=2 (Failed): telegraphed failure

TRUE_THETA = {0: THETA_CATASTROPHIC, 1: THETA_GRADUAL}


def build_network() -> Network:
    theta5d = np.zeros((3, 3, 2, 2, 2))
    theta5d[0, 2, :, 0, 1] = THETA_CATASTROPHIC
    theta5d[1, 2, :, 0, 1] = THETA_GRADUAL

    net = Network()
    net.add_component(Component("P", Q_P, trigger_states={2}))
    net.add_component(Component("C", Q_C, trigger_states={1}))
    net.add_dependency("P", "C", theta5d)
    return net


def run(T_max: float, n_reps: int, seed: int, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("STUDY D: CTBN ABLATION - Enriched (src_prev) vs. Collapsed Estimation")
    print("=" * 70)
    print(f"\nTrue coupling: catastrophic (Healthy->Failed) theta={THETA_CATASTROPHIC:+.2f}, "
          f"gradual (Degraded->Failed) theta={THETA_GRADUAL:+.2f}")
    print(f"Simulating M={n_reps} replications, T_max={T_max} days...")

    trajectories = []
    for m in range(n_reps):
        net = build_network()
        traj = simulate_gillespie(net, T_max=T_max, seed=seed + m)
        trajectories.append(traj)
    print("  ...done.")

    net = build_network()

    # --- Collapsed (current-state-only, CTBN-equivalent) fit ---
    exposures_c, counts_c = compute_exposures_and_counts(net, trajectories)
    T_0 = exposures_c["C"].get((0, (0,)), 0.0)
    T_1 = exposures_c["C"].get((0, (1,)), 0.0)
    n_0 = counts_c["C"].get((0, 1, (0,)), 0)
    n_1 = counts_c["C"].get((0, 1, (1,)), 0)
    theta_collapsed, se_collapsed = estimate_theta_single_parent(n_0, T_0, n_1, T_1, 0, 1)

    # --- Enriched (src_prev-stratified) fit ---
    exposures_e, counts_e = compute_exposures_and_counts_by_prev_state(net, trajectories, "P", "C")
    enriched = estimate_theta_by_previous_state(exposures_e, counts_e, 0, 1, [0, 1])

    print("\n" + "-" * 70)
    print("COLLAPSED ESTIMATE (current-state-only, CTBN-equivalent)")
    print("-" * 70)
    print(f"  n_0={n_0} T_0={T_0:.1f}   n_1={n_1} T_1={T_1:.1f}")
    print(f"  theta_hat = {theta_collapsed:+.4f} +/- {se_collapsed:.4f}")
    for prev, true_val in TRUE_THETA.items():
        err = theta_collapsed - true_val
        z = err / se_collapsed if se_collapsed > 0 else float("nan")
        print(f"    vs. true {'catastrophic' if prev == 0 else 'gradual':<13} ({true_val:+.2f}): "
              f"error={err:+.4f}  ({abs(z):.1f} SE away)")

    print("\n" + "-" * 70)
    print("ENRICHED ESTIMATE (stratified by parent's previous state)")
    print("-" * 70)
    rows = []
    for prev in [0, 1]:
        label = "catastrophic (Healthy->Failed)" if prev == 0 else "gradual (Degraded->Failed)"
        true_val = TRUE_THETA[prev]
        theta_hat, se = enriched[prev]
        err = theta_hat - true_val
        z = err / se if se > 0 else float("nan")
        T0 = exposures_e.get((0, prev, 0), 0.0)
        T1 = exposures_e.get((0, prev, 1), 0.0)
        n0 = counts_e.get((0, 1, prev, 0), 0)
        n1 = counts_e.get((0, 1, prev, 1), 0)
        print(f"  src_prev={prev} [{label}]: n_0={n0} T_0={T0:.1f}  n_1={n1} T_1={T1:.1f}")
        print(f"    theta_hat = {theta_hat:+.4f} +/- {se:.4f}   vs. true {true_val:+.2f}: "
              f"error={err:+.4f}  ({abs(z):.1f} SE away)")
        rows.append({
            "src_prev": prev,
            "pathway": label,
            "true_theta": true_val,
            "enriched_theta_hat": theta_hat,
            "enriched_se": se,
            "enriched_error": err,
            "collapsed_theta_hat": theta_collapsed,
            "collapsed_se": se_collapsed,
            "collapsed_error": theta_collapsed - true_val,
        })

    df = pd.DataFrame(rows)
    csv_path = output_dir / "ctbn_ablation_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")

    report_path = output_dir / "ctbn_ablation_report.txt"
    with open(report_path, "w") as f:
        f.write("STUDY D: CTBN ABLATION REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Replications (M): {n_reps}\nHorizon T: {T_max} days\nSeed: {seed}\n\n")
        f.write(f"True catastrophic theta (src_prev=0): {THETA_CATASTROPHIC:+.2f}\n")
        f.write(f"True gradual theta (src_prev=1):      {THETA_GRADUAL:+.2f}\n\n")
        f.write(f"Collapsed (CTBN-equivalent) theta_hat: {theta_collapsed:+.4f} +/- {se_collapsed:.4f}\n\n")
        f.write(df.to_string(index=False) + "\n")

    print(f"Report saved to: {report_path}")
    print("\n" + "=" * 70)
    print("SUCCESS: Study D completed.")
    print("=" * 70)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Study D: CTBN Ablation")
    parser.add_argument("--T_max", type=float, default=20000.0,
                        help="Simulation horizon per replication (default: 20000.0)")
    parser.add_argument("--datasets", type=int, default=60,
                        help="Number of independent simulation replications (default: 60)")
    parser.add_argument("--seed", type=int, default=303,
                        help="Master RNG seed (default: 303)")
    parser.add_argument("--output_dir", type=str, default="output",
                        help="Output directory for CSV/report (default: 'output')")
    args = parser.parse_args()

    run(args.T_max, args.datasets, args.seed, Path(args.output_dir))

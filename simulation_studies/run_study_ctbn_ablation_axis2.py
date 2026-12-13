"""
Study D2: CTBN ablation, second enrichment axis - target's own state at
the moment of the parent's transition.

Study D (run_study_ctbn_ablation.py) tested the src_prev axis: a
parent's coupling effect depending on which state it transitioned FROM.
This script tests the model's other enrichment axis -
`states_at_last_parent_transition`, i.e. `s_{j|i}^{at\\_event}` in the
paper - a coupling effect depending on what state the TARGET itself was
in at the exact moment the parent transitioned.

Scenario: a parent P (Healthy/Failed) fails and stresses a child C
(Working/Degraded/Failed) on C's Degraded->Failed transition. The
stress's severity depends on whether C was already Degraded when P
failed (already-weakened, severe compounding) versus still Working at
that moment (mild, dissipates by the time C itself degrades later).
Both cases route through the same current-trigger-state on P, so a
current-state-only (CTBN-equivalent) model cannot distinguish them -
only the tgt_at_event axis can.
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
    compute_exposures_and_counts_by_tgt_at_event,
    estimate_theta_by_tgt_at_event,
)

# Parent P: 0=Healthy, 1=Failed.
Q_P = np.array([[-0.1, 0.1], [1.0, -1.0]])
# Child C: 0=Working, 1=Degraded, 2=Failed.
Q_C = np.array([
    [-0.05, 0.05, 0.0],
    [0.30, -0.35, 0.05],
    [1.00, 0.00, -1.00],
])

THETA_MILD = 0.5     # C was Working (tgt_at_event=0) when P last failed
THETA_SEVERE = 3.0   # C was already Degraded (tgt_at_event=1) when P last failed

TRUE_THETA = {0: THETA_MILD, 1: THETA_SEVERE}


def build_network() -> Network:
    theta5d = np.zeros((2, 2, 3, 3, 3))
    theta5d[0, 1, 0, 1, 2] = THETA_MILD
    theta5d[0, 1, 1, 1, 2] = THETA_SEVERE

    net = Network()
    net.add_component(Component("P", Q_P, trigger_states={1}))
    net.add_component(Component("C", Q_C, trigger_states={2}))
    net.add_dependency("P", "C", theta5d)
    return net


def run(T_max: float, n_reps: int, seed: int, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("STUDY D2: CTBN ABLATION, AXIS 2 - target's-state-at-parent-event")
    print("=" * 70)
    print(f"\nTrue coupling on C's Degraded->Failed transition: "
          f"mild (C was Working when P failed) theta={THETA_MILD:+.2f}, "
          f"severe (C already Degraded when P failed) theta={THETA_SEVERE:+.2f}")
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
    T_0 = exposures_c["C"].get((1, (0,)), 0.0)
    T_1 = exposures_c["C"].get((1, (1,)), 0.0)
    n_0 = counts_c["C"].get((1, 2, (0,)), 0)
    n_1 = counts_c["C"].get((1, 2, (1,)), 0)
    theta_collapsed, se_collapsed = estimate_theta_single_parent(n_0, T_0, n_1, T_1, 1, 2)

    # --- Enriched (tgt_at_event-stratified) fit ---
    exposures_e, counts_e = compute_exposures_and_counts_by_tgt_at_event(net, trajectories, "P", "C")
    enriched = estimate_theta_by_tgt_at_event(exposures_e, counts_e, 1, 2, [0, 1])

    print("\n" + "-" * 70)
    print("COLLAPSED ESTIMATE (current-state-only, CTBN-equivalent)")
    print("-" * 70)
    print(f"  n_0={n_0} T_0={T_0:.1f}   n_1={n_1} T_1={T_1:.1f}")
    print(f"  theta_hat = {theta_collapsed:+.4f} +/- {se_collapsed:.4f}")
    for tgt_ev, true_val in TRUE_THETA.items():
        err = theta_collapsed - true_val
        z = err / se_collapsed if se_collapsed > 0 else float("nan")
        label = "mild" if tgt_ev == 0 else "severe"
        print(f"    vs. true {label:<8} ({true_val:+.2f}): error={err:+.4f}  ({abs(z):.1f} SE away)")

    print("\n" + "-" * 70)
    print("ENRICHED ESTIMATE (stratified by target's state at parent-event)")
    print("-" * 70)
    rows = []
    for tgt_ev in [0, 1]:
        label = "mild (C Working at P's failure)" if tgt_ev == 0 else "severe (C already Degraded at P's failure)"
        true_val = TRUE_THETA[tgt_ev]
        theta_hat, se = enriched[tgt_ev]
        err = theta_hat - true_val
        z = err / se if se > 0 else float("nan")
        T0 = exposures_e.get((1, tgt_ev, 0), 0.0)
        T1 = exposures_e.get((1, tgt_ev, 1), 0.0)
        n0 = counts_e.get((1, 2, tgt_ev, 0), 0)
        n1 = counts_e.get((1, 2, tgt_ev, 1), 0)
        print(f"  tgt_at_event={tgt_ev} [{label}]: n_0={n0} T_0={T0:.1f}  n_1={n1} T_1={T1:.1f}")
        print(f"    theta_hat = {theta_hat:+.4f} +/- {se:.4f}   vs. true {true_val:+.2f}: "
              f"error={err:+.4f}  ({abs(z):.1f} SE away)")
        rows.append({
            "tgt_at_event": tgt_ev,
            "regime": label,
            "true_theta": true_val,
            "enriched_theta_hat": theta_hat,
            "enriched_se": se,
            "enriched_error": err,
            "collapsed_theta_hat": theta_collapsed,
            "collapsed_se": se_collapsed,
            "collapsed_error": theta_collapsed - true_val,
        })

    df = pd.DataFrame(rows)
    csv_path = output_dir / "ctbn_ablation_axis2_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")

    report_path = output_dir / "ctbn_ablation_axis2_report.txt"
    with open(report_path, "w") as f:
        f.write("STUDY D2: CTBN ABLATION, AXIS 2 REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Replications (M): {n_reps}\nHorizon T: {T_max} days\nSeed: {seed}\n\n")
        f.write(f"True mild theta (tgt_at_event=0):   {THETA_MILD:+.2f}\n")
        f.write(f"True severe theta (tgt_at_event=1): {THETA_SEVERE:+.2f}\n\n")
        f.write(f"Collapsed (CTBN-equivalent) theta_hat: {theta_collapsed:+.4f} +/- {se_collapsed:.4f}\n\n")
        f.write(df.to_string(index=False) + "\n")

    print(f"Report saved to: {report_path}")
    print("\n" + "=" * 70)
    print("SUCCESS: Study D2 completed.")
    print("=" * 70)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Study D2: CTBN Ablation, Axis 2")
    parser.add_argument("--T_max", type=float, default=20000.0,
                        help="Simulation horizon per replication (default: 20000.0)")
    parser.add_argument("--datasets", type=int, default=120,
                        help="Number of independent simulation replications (default: 120)")
    parser.add_argument("--seed", type=int, default=303,
                        help="Master RNG seed (default: 303)")
    parser.add_argument("--output_dir", type=str, default="output",
                        help="Output directory for CSV/report (default: 'output')")
    args = parser.parse_args()

    run(args.T_max, args.datasets, args.seed, Path(args.output_dir))

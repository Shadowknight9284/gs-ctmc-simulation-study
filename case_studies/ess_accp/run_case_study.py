"""
Real-data case study: does the GS-CTMC estimation pipeline recover a
*known* causal coupling from real industrial sensor data, and does it
give a qualitatively weaker signal for a pair of subsystems that are not
part of the known causal relationship?

This directly addresses the paper's Limitation 6 (synthetic-only
empirical validation) with one real, if modest and exploratory, evidence
point. See case_studies/ess_accp/README.md for the full writeup,
including honest caveats about what this case study does and does not
establish.

Ground truth (from Mogensen, Rathsman & Nilsson, "Causal discovery in a
complex industrial system: A time series benchmark", arXiv:2310.18654,
describing the ESS Accelerator Cryoplant / ACCP):
  - Positive case: cold Compressor 3 (C3) -> Sub-atmospheric Pressure
    compressor (SP). The paper states explicitly: "SPWE is measured along
    the edge C3 -> SP" - i.e. this is a textually-confirmed real causal
    edge in the plant's ground-truth causal graph (their Figure 3), not
    read off an image.
  - Comparison case: Adsorber 1 (A1) and the Subcooler (S). These are far
    apart in the plant's physical flow topology (Figure 2 of the paper:
    A1 sits near the warm end close to T1/T2, S sits deep in the cold end
    near T6) and are not adjacent in the causal graph description in the
    paper's text. This is a WEAKER claim than the positive case - it is a
    physical-distance heuristic, not a textually-confirmed non-edge - and
    is reported as such, not as a "true negative."

Data: the ESS "reduced sample" dataset (Zenodo record 10679737, ~80MB),
3 operating periods, raw per-PV timestamped sensor logs. See README.md
for the download instructions; this script expects the extracted
`accp_dataset_reduced/` directory (containing Period_1/, Period_2/,
Period_3/ subfolders) and takes its path as a command-line argument or
the ESS_ACCP_DATA_ROOT environment variable.

One representative pressure-transducer PV per subsystem is used (PT_*
naming = pressure transducer), chosen because it exists for all four
subsystems and is a physically comparable sensor type across all of them:
  C3: PT_34750   SP: PT_24000   A1: PT_31220   S: PT_33710

Method: each PV is discretized into 2 states via its own median computed
across all 3 periods pooled (a simple, reproducible, not
physically-calibrated threshold - the dataset's own paper notes "no data
cleaning was done... PV may also be frozen or malfunction", i.e.
real-world messiness is expected and acknowledged by the original
authors, so a generic median split is a defensible first-pass choice
absent plant-specific operational setpoints). Each period is treated as
an independent observation window (a separate Trajectory) and pooled via
compute_exposures_and_counts, which natively supports multiple
trajectories - this matches the paper's own description of the 3 periods
as separate constant-setpoint regimes.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from ctmc_network.experiments.real_data import infer_network_topology
from ctmc_network.simulation.trajectory import Trajectory, Event
from ctmc_network.estimation.data_prep import compute_exposures_and_counts
from ctmc_network.estimation.theta_estimator import (
    estimate_theta_single_parent, estimate_theta_multi_parent,
)

PERIODS = ["Period_1", "Period_2", "Period_3"]

PAIRS = {
    "positive (ground-truth edge C3 -> SP)": ("C3", "PT_34750", "SP", "PT_24000"),
    "comparison (A1, S - physically distant, not a confirmed edge)": ("A1", "PT_31220", "S", "PT_33710"),
}


def load_all_periods(data_root, subsystem, pv):
    frames = []
    for period in PERIODS:
        path = f"{data_root}/{period}/{subsystem}/{pv}.csv"
        df = pd.read_csv(path)
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True)
        df = df.sort_values("Timestamp").reset_index(drop=True)
        frames.append(df)
    return frames


def discretize_to_state_changes(frames, median):
    """Collapse each period's high-frequency readings into discretized
    state-change events (rows where the >median state actually flips)."""
    out = []
    for df in frames:
        d = df.copy()
        d["state"] = (d["Value"] > median).astype(int)
        changes = d["state"] != d["state"].shift(1)
        transitions = d[changes].reset_index(drop=True)
        out.append(transitions)
    return out


def build_event_rows(sensor_name, transitions_per_period):
    """Per period: timestamps reset to seconds-since-period-start (each
    period is its own observation window with its own t=0)."""
    per_period_rows = []
    for transitions in transitions_per_period:
        t0 = transitions["Timestamp"].iloc[0]
        rows = []
        prev_state = transitions["state"].iloc[0]
        prev_time = transitions["Timestamp"].iloc[0]
        for i in range(1, len(transitions)):
            cur_state = transitions["state"].iloc[i]
            cur_time = transitions["Timestamp"].iloc[i]
            duration = (cur_time - prev_time).total_seconds()
            rows.append({
                "timestamp": (cur_time - t0).total_seconds(),
                "component_id": sensor_name,
                "state_before": prev_state,
                "state_after": cur_state,
                "duration_seconds": duration,
            })
            prev_state = cur_state
            prev_time = cur_time
        per_period_rows.append(rows)
    return per_period_rows


def run_pair(data_root, label, src_sub, src_pv, tgt_sub, tgt_pv):
    print(f"\n{'='*70}\n{label}\n{'='*70}")
    print(f"source: {src_sub}/{src_pv}   target: {tgt_sub}/{tgt_pv}")

    src_frames = load_all_periods(data_root, src_sub, src_pv)
    tgt_frames = load_all_periods(data_root, tgt_sub, tgt_pv)

    src_median = pd.concat(src_frames)["Value"].median()
    tgt_median = pd.concat(tgt_frames)["Value"].median()
    print(f"source median (pooled across periods) = {src_median:.4f}")
    print(f"target median (pooled across periods) = {tgt_median:.4f}")

    src_trans = discretize_to_state_changes(src_frames, src_median)
    tgt_trans = discretize_to_state_changes(tgt_frames, tgt_median)
    for period, st, tt in zip(PERIODS, src_trans, tgt_trans):
        print(f"  {period}: source {len(st)} state changes, target {len(tt)} state changes")

    src_rows_per_period = build_event_rows("src", src_trans)
    tgt_rows_per_period = build_event_rows("tgt", tgt_trans)

    edges = [("src", "tgt")]
    all_rows = []
    for rows in src_rows_per_period:
        all_rows.extend(rows)
    for rows in tgt_rows_per_period:
        all_rows.extend(rows)
    combined_df = pd.DataFrame(all_rows)

    net = infer_network_topology(combined_df, edges=edges, n_states=2)
    print(f"src Q = {net.components['src'].Q.tolist()}")
    print(f"tgt Q = {net.components['tgt'].Q.tolist()}")

    trajectories = []
    for period_idx in range(len(PERIODS)):
        src_rows = src_rows_per_period[period_idx]
        tgt_rows = tgt_rows_per_period[period_idx]
        period_rows = sorted(src_rows + tgt_rows, key=lambda r: r["timestamp"])
        if not period_rows:
            continue
        period_df = pd.DataFrame(period_rows)

        current_states = {
            "src": src_trans[period_idx]["state"].iloc[0],
            "tgt": tgt_trans[period_idx]["state"].iloc[0],
        }
        previous_states = {"src": None, "tgt": None}
        states_at_last_parent_transition = {("src", "tgt"): current_states["tgt"]}

        events = [Event(
            time=0.0, states=dict(current_states), component=None,
            from_state=None, to_state=None,
            previous_states=dict(previous_states),
            states_at_last_parent_transition=dict(states_at_last_parent_transition),
        )]
        T_max = 0.0
        for _, row in period_df.iterrows():
            cid = row["component_id"]
            t = float(row["timestamp"])
            from_state = int(row["state_before"])
            to_state = int(row["state_after"])
            if current_states[cid] != from_state:
                continue  # defensive: shouldn't happen for internally-built rows
            previous_states[cid] = from_state
            current_states[cid] = to_state
            if cid == "src":
                states_at_last_parent_transition[("src", "tgt")] = current_states["tgt"]
            events.append(Event(
                time=t, states=dict(current_states), component=cid,
                from_state=from_state, to_state=to_state,
                previous_states=dict(previous_states),
                states_at_last_parent_transition=dict(states_at_last_parent_transition),
            ))
            T_max = max(T_max, t)

        trajectories.append(Trajectory(
            events=events, T_max=T_max, warmup=0.0,
            component_ids=["src", "tgt"],
        ))

    exposures, counts = compute_exposures_and_counts(net, trajectories)
    T_0 = exposures["tgt"].get((0, (0,)), 0.0)
    T_1 = exposures["tgt"].get((0, (1,)), 0.0)
    n_0 = counts["tgt"].get((0, 1, (0,)), 0)
    n_1 = counts["tgt"].get((0, 1, (1,)), 0)
    print(f"\ntarget (0->1) transitions while source=OFF: n_0={n_0}, exposure T_0={T_0:.1f}s")
    print(f"target (0->1) transitions while source=ON:  n_1={n_1}, exposure T_1={T_1:.1f}s")

    if T_0 <= 0 or T_1 <= 0:
        print("ESTIMATION FAILED: zero exposure in one configuration (no theta estimable).")
        return None

    rate_0 = n_0 / T_0 if T_0 > 0 else float('nan')
    rate_1 = n_1 / T_1 if T_1 > 0 else float('nan')
    print(f"raw empirical rate while source=OFF: {rate_0:.6f} /s")
    print(f"raw empirical rate while source=ON:  {rate_1:.6f} /s")

    try:
        theta_hat, se = estimate_theta_single_parent(n_0, T_0, n_1, T_1, 0, 1)
        z = theta_hat / se if se > 0 else float('nan')
        print(f"theta_hat = {theta_hat:+.4f} +/- {se:.4f}   (z = {z:+.2f})  [closed-form MLE]")
        return theta_hat, se, z
    except ValueError as e:
        print(f"closed-form MLE failed ({e}); falling back to Firth-penalized GLM "
              f"(handles complete separation with finite estimates).")
        exposures_1p = {(0,): T_0, (1,): T_1}
        counts_1p = {(0,): n_0, (1,): n_1}
        theta_vec, se_vec, Q_hat, Q_se = estimate_theta_multi_parent(
            counts_1p, exposures_1p, n_parents=1, k=0, l=1, regularization='firth',
        )
        theta_hat, se = float(theta_vec[0]), float(se_vec[0])
        z = theta_hat / se if se > 0 else float('nan')
        print(f"theta_hat = {theta_hat:+.4f} +/- {se:.4f}   (z = {z:+.2f})  [Firth-penalized GLM]")
        print(f"jointly-fitted baseline Q_hat = {Q_hat:.6f} +/- {Q_se:.6f}")
        return theta_hat, se, z


if __name__ == "__main__":
    data_root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("ESS_ACCP_DATA_ROOT")
    if not data_root:
        print("Usage: python run_case_study.py <path-to-accp_dataset_reduced> "
              "(or set ESS_ACCP_DATA_ROOT). See README.md for download instructions.")
        sys.exit(1)

    results = {}
    for label, (src_sub, src_pv, tgt_sub, tgt_pv) in PAIRS.items():
        results[label] = run_pair(data_root, label, src_sub, src_pv, tgt_sub, tgt_pv)

    print(f"\n{'='*70}\nSUMMARY\n{'='*70}")
    for label, res in results.items():
        if res is None:
            print(f"{label}: FAILED")
        else:
            theta_hat, se, z = res
            print(f"{label}: theta_hat={theta_hat:+.4f} +/- {se:.4f}  (z={z:+.2f})")

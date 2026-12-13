# ESS ACCP real-data case study

A real-data validation exercise for the GS-CTMC coupling estimator,
addressing the paper's Limitation 6 (all prior validation was on
synthetic data).

## Dataset

Mogensen, S. W., Rathsman, K., & Nilsson, P. (2024). *Causal Learning at
ESS: A Time Series Benchmark* (reduced dataset). Zenodo.
https://zenodo.org/records/10679737 (~80 MB `accp_dataset_reduced.zip`).
This is a reduced sample of the full dataset described in Mogensen,
Rathsman & Nilsson, "Causal discovery in a complex industrial system: A
time series benchmark" (arXiv:2310.18654), which documents the European
Spallation Source (ESS) Accelerator Cryoplant (ACCP) — 35 subsystems, 3
operating periods with distinct constant setpoints, raw per-PV
timestamped sensor logs, and an expert-constructed ground-truth causal
graph over the subsystems.

To reproduce:
```bash
curl -L -o accp_dataset_reduced.zip \
  https://zenodo.org/api/records/10679737/files/accp_dataset_reduced.zip/content
unzip accp_dataset_reduced.zip -d accp_dataset_reduced
python run_case_study.py accp_dataset_reduced/accp_dataset_reduced
```
(the zip's internal top-level folder name may already be
`accp_dataset_reduced/`; point the script at whichever directory directly
contains `Period_1/`, `Period_2/`, `Period_3/`.)

The full dataset (Zenodo record 10641290, ~5.5 GB) additionally documents
a machine-readable adjacency matrix and `systemoverview.csv` metadata
file per the paper's Appendix A; these were not present in the reduced
sample and were not downloaded for this case study (5.5 GB was judged
disproportionate for a single exploratory case study). Ground truth here
instead comes directly from the paper's text, quoted below.

## Question

Does the GS-CTMC theta estimator, run on real sensor data with no domain
tuning beyond an arbitrary discretization threshold, produce a
qualitatively different coupling estimate for a pair of subsystems with a
**known, textually-confirmed causal edge** versus a pair that is **not**
part of the documented causal relationship?

## Method

- **Positive case**: cold Compressor 3 (`C3`) → Sub-atmospheric Pressure
  compressor (`SP`). The source paper states explicitly: *"SPWE is
  measured along the edge C3 → SP"* — a real causal edge in the plant's
  ground-truth causal graph, confirmed from the paper's prose (not read
  off the graph figure).
- **Comparison case**: Adsorber 1 (`A1`) and the Subcooler (`S`). These
  are physically distant in the plant's flow topology (the source
  paper's Figure 2: `A1` sits near the warm end close to `T1`/`T2`, `S`
  sits deep in the cold end near `T6`) and are not mentioned as adjacent
  anywhere in the paper's causal-graph description. **This is a weaker
  claim than the positive case** — physical distance is a heuristic
  proxy for "probably not directly causally linked," not a
  textually-confirmed non-edge — and it is reported as such below, not
  as a validated true negative.
- One pressure-transducer PV (`PT_*`) per subsystem, present in all four
  subsystems, used as each component's observed variable: `C3:
  PT_34750`, `SP: PT_24000`, `A1: PT_31220`, `S: PT_33710`.
- Each PV discretized into a 2-state process via its own median, pooled
  across all 3 periods. This is an arbitrary, not physically-calibrated
  threshold — no plant-specific operational setpoints were available to
  us. The source paper itself notes "no data cleaning was done... [a] PV
  may also be frozen or malfunction," so real-world messiness here is
  expected and acknowledged by the original authors, not introduced by
  this discretization step.
- Each of the 3 operating periods is treated as an independent
  observation window (its own `Trajectory`, its own t=0), pooled via
  `compute_exposures_and_counts` — this is the same multi-trajectory
  pooling machinery used for simulated multi-replication studies
  elsewhere in the repo, run here unmodified on real data via
  `ctmc_network.experiments.real_data.infer_network_topology`.
- theta estimated via the closed-form single-parent MLE
  (`estimate_theta_single_parent`); when the data show complete
  separation (one config with zero observed transitions), falls back to
  the Firth-penalized GLM (`estimate_theta_multi_parent(...,
  regularization='firth')`), which is designed for exactly this case
  (Heinze & Schemper 2002).

## Results

| Pair | n₀ (src OFF) | T₀ (s) | n₁ (src ON) | T₁ (s) | θ̂ | SE | z |
|---|---|---|---|---|---|---|---|
| C3 → SP (ground-truth edge) | 0 | 2011.6 | 169 | 2688.9 | **+5.54** | 1.42 | +3.91 |
| A1, S (physically distant) | 7099 | 2547.3 | 6561 | 3140.1 | **−0.29** | 0.017 | −16.82 |

Run with:
```bash
python run_case_study.py <path-to-accp_dataset_reduced>
```

## Interpretation (honest, not oversold)

- **Effect size, not just significance, is the meaningful comparison
  here.** Both z-scores are large in magnitude (the A1/S pair has
  thousands of observed transitions, so even a small effect is
  "significant" — z is not comparable in scale across the two pairs
  because sample sizes differ by orders of magnitude). The effect *size*
  is the more honest comparison: θ̂ = +5.54 corresponds to a ≈254×
  multiplicative rate increase (`exp(5.54)`); θ̂ = −0.29 corresponds to a
  ≈25% rate *decrease* (`exp(-0.29) ≈ 0.75`). The known real causal edge
  produces an estimated effect roughly two orders of magnitude larger
  than the physically-distant comparison pair.
- **All 169 observed SP activations in the positive case occurred while
  C3 was in its high-pressure state** (`n₀ = 0`) — complete separation in
  the raw data, not an estimation artifact. This is a strikingly clean
  empirical association for a known real edge, on completely unprocessed
  sensor data with an arbitrary discretization.
- **The comparison pair's estimate is not zero, and is not required to
  be.** A1 and S are not confirmed non-adjacent — they may share
  indirect physical coupling (both on the same helium refrigeration
  loop), confounding from a shared plant-wide operating regime, or
  autocorrelation inflating apparent significance despite the small
  effect size. This case study does not attempt to control for such
  confounds; it is a single exploratory comparison, not a calibrated
  hypothesis test, and should not be read as proof the estimator has
  correct false-positive control.
- **This is one edge from one real system, discretized one way.** It
  demonstrates that (a) the real-data ingestion pipeline
  (`experiments/real_data.py`) works end-to-end on messy, sub-second,
  multi-sensor real data, and (b) the coupling estimator's output is at
  least directionally consistent with known real-world structure in this
  one case. It is not a systematic validation study, does not establish
  calibrated false-positive/false-negative rates, and does not replace
  the synthetic recovery studies (which control ground truth exactly).
  See the paper's Limitations section for how this is framed there.

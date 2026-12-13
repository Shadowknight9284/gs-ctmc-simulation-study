# Simulation suite plan

*Branch `study/large-network`. Status: plan approved, not yet implemented.*

**Decisions made (Oct 19, 2026):**
1. Graph families span **easy to hard identifiability**. Each run gets an identifiability
   score, and reporting focuses on the identifiable regime while showing where it breaks (§1a).
2. **Streaming sufficient statistics** in the simulator: approved, as an opt-in mode with a
   bit-for-bit equivalence test (§4a).
3. **CPU first, then GPU** (Phase 7).
4. **Null edges:** about 30% of candidates, half random and half "hard" (§1b).
5. **Estimators compared:** current-state GLM, pathway-stratified, and conditional (on
   confounded configs); Firth/MAP only where separation occurs; Bayesian later (§3a).

## Goal
Run the GS-CTMC simulator and estimators across a **large collection of hyperparameter
settings** (network size, parents and children per node, state counts, rates, coupling
structure, confounding, log length) and report **aggregate statistics**: how accuracy,
calibration, identifiability, and detection depend on those settings.

Three uses, in order:
1. **Monte Carlo evaluation** of estimators: bias, RMSE, coverage, false edges as functions
   of the hyperparameters.
2. **Simulation-based calibration (SBC)** of the Bayesian method in research-plan Aim 2:
   draw parameters from the prior, simulate, fit, and check that posterior ranks are uniform.
3. **Posterior-predictive checks** for real logs: simulate from fitted parameters and compare
   with the observed log.

*Fitting real data does not need the suite.* The path likelihood is exact, so real logs are
fit directly (MLE, or MCMC on the likelihood). Likelihood-free methods (ABC/SBI) are only
needed if part of the process becomes unobserved (hidden regimes, partial observation).

## What exists already (reuse, don't duplicate)
- `experiments/scenario_config.py`: `ScenarioConfig` dataclass, grid generator, deterministic
  seeds. It is limited to small binary networks with categorical "sparse/dense" and
  "low/high volatility" settings.
- `experiments/study_runner.py`: per-scenario replications plus availability diagnostics
  (no estimation recovery).
- `simulation/batch.py`: multiprocessing over replications.
- `simulation_studies/run_study_large_network.py`: the large network builder plus the
  estimation-recovery metrics. This is the prototype of one suite run.

Keep the existing modules for paper reproduction. Build the suite as a new subpackage.

## 1. Hyperparameter space (the config schema)

| Group | Hyperparameter | Example range | Notes |
|---|---|---|---|
| **Graph** | `n_components` | 10 – 300 | |
| | `graph_family` | random DAG, layered (power-grid-like), tree, scale-free | topology matters as much as size |
| | `in_degree` distribution, `max_in` | uniform 0..k, Poisson(μ) capped; k ≤ 6 | |
| | `max_out` | ≤ 6 | |
| | `feedback_frac` | 0 – 0.2 | cycles |
| **Components** | `n_states` | {2,…,5} or a distribution | |
| | degradation / repair / partial-repair rate ranges | as in study E | controls how often parents are "active" |
| | `trigger` | failed / top-2 / custom | |
| **Coupling** | θ distribution | U(a,b), N(μ,σ) | |
| | `null_edge_frac` | 0 – 0.5 | candidate edges with θ = 0, needed for **false-edge rates** |
| | pathway heterogeneity Δθ | 0 – 2 | different θ by the parent's previous state |
| | at-event heterogeneity | 0 – 2 | different θ by the child's state at the parent's event |
| | pairwise interactions | off / on | |
| **Confounding** | hidden regimes: count, switching rates, effect sizes | 0–3 regimes | the "shared condition" study |
| | per-unit frailty κ | ∞ (none) – 0.5 | fleets |
| **Observation** | `T_max`, `warmup` | 10² – 10⁴ days | information budget |
| | left-censoring of memory records | known / unknown start | |
| | missing windows, clock skew | off / on | real-log realism |
| **Estimation** | estimator list | current-state GLM, stratified, Firth, conditional, Bayesian (later) | |
| **Replication** | `n_reps`, `base_seed` | 10–50 | |

### 1a. Identifiability: span easy → hard, and measure it
Identifiability is a property of graph **plus** rates **plus** log length, not of a graph
family alone. Each run therefore records an **identifiability score**:
- share of (child, transition) designs with full column rank on the observed support;
- median informative events per coupling parameter (child events while that parent is active);
- share of parameters whose plain MLE exists (no separation);
- median condition number of the information matrix (near-collinearity between parents).

Graph families are chosen to span the range:

| Family | Expected difficulty | Why |
|---|---|---|
| Random sparse DAG | easy | parents rarely co-activate |
| Layered (power-grid-like) | medium | upstream failures activate whole layers together |
| Hub / star | medium–hard | one parent drives many children; correlated downstream activity |
| Sibling-heavy (shared grandparents) | hard | parents of a child are themselves co-driven, so collinear |
| Feedback loops | hard | circular activation; information depends on long-run mixing |
| Long chains | hard at depth | rare activation far from the source |

Results are reported in two layers: (i) estimator performance **conditional on** an
identifiable design, and (ii) the **boundary map**, showing which hyperparameters push runs
out of the identifiable region.

### 1b. Null edges
About 30% of each child's candidate parents are **null** (true θ = 0), so false positives
can be measured:
- half **random** non-parents (easy nulls);
- half **hard** nulls: siblings (another child of the same parent), grandparents (the
  parent's parent), the reverse direction, and components driven by the same hidden regime.

False-positive rates are reported separately for random and hard nulls.

Configs are written in YAML. A sweep file specifies either:
- a **grid** (all combinations of a few factors);
- a **space-filling design** (Latin hypercube or Sobol sample of many factors, for
  continuous ranges); or
- **named scenarios** (hand-picked).

## 2. Architecture

```
src/ctmc_network/experiments/suite/
  config.py      # dataclasses: GraphSpec, ComponentSpec, CouplingSpec, ConfoundSpec, ObsSpec, RunSpec
                 # YAML load/save; config hash -> run_id
  design.py      # expand a sweep: grid / Latin hypercube / Sobol / named list -> list[RunSpec]
  generators.py  # graph families, rate samplers, theta tensors (pathway/at-event/null edges), regimes
  run.py         # run_one(RunSpec) -> results (simulate -> sufficient stats -> fit -> metrics)
  metrics.py     # per-parameter, per-edge, per-run metrics
  execute.py     # parallel executor: memory-aware worker count, resume, retries, logging
  aggregate.py   # combine runs; MC SEs; meta-models (error ~ hyperparameters)
  cli.py         # `ctmc-suite run sweep.yaml`, `ctmc-suite aggregate out/`
```

**Per-run pipeline:** build network → simulate → compute sufficient statistics →
**discard the trajectory** → fit each estimator → metrics → write results.

**Seeds:** derive every run's seed from `(base_seed, run_id, rep)` with
`numpy.random.SeedSequence`, so any single run can be reproduced in isolation.

**Storage** (one directory per sweep), with Parquet as the default format:
- `runs.parquet`: one row per (config, rep). Hyperparameters, runtime, memory, events,
  run-level metrics.
- `params.parquet`: one row per estimated parameter. True value, estimate, SE, estimator,
  information measures.
- `edges.parquet`: one row per candidate edge. True edge or null, test statistic,
  inclusion probability.
- `manifest.json`: package version, git commit, environment, sweep config.
- Skip runs whose `run_id` already exists. This gives resume after crashes for free.

## 3. Metrics

**Per parameter:**
- bias, RMSE, median |error|;
- 95% coverage and interval width;
- separation / Firth flags;
- informative events while the parent was active;
- whether the design has full rank.

**Per edge (needs null edges):**
- TPR and FPR at α = 0.05;
- AUC of |z| (or inclusion probability) for true vs. null edges;
- false discovery rate.

**Per run:**
- baseline-rate error;
- share of identifiable parameters;
- runtime and peak memory;
- system availability and cascade-size statistics (reuse `experiments/diagnostics.py`).

**Aggregate (across runs):**
- every metric with a **Monte Carlo SE**;
- **meta-regression**: e.g. log RMSE ~ log(informative events) + n_parents + Δθ + regime
  strength + …;
- partial-dependence plots;
- optionally, Sobol sensitivity indices showing which hyperparameters matter most.

### 3a. Estimators compared

| Estimator | Status | Used in |
|---|---|---|
| Current-state multi-parent Poisson GLM | exists (`estimate_theta_multi_parent`) | every config (baseline) |
| Pathway-stratified (enriched) | exists for single edges (`enriched_estimator.py`); generalize to multi-parent | every config with history effects |
| Conditional / frailty-robust | exists on branch `gamma-frailty` | fleet and shared-condition configs |
| Firth / MAP | exists; detector and MAP bugs fixed in Phase 0 | only where separation actually occurs |
| Bayesian block selection (Aim 2) | to build | Phase 5 |

## 4. Compute budget (measured, not guessed)

Study E (150 components, about 121k events): simulation 5.6 s, estimation 10.8 s,
**peak memory 3.5 GB**. Time and memory scale roughly with the number of events.

- **The memory limit sets the parallelism.** About 23 GB free means about 5 parallel
  workers at that size, or more for smaller networks. The executor should pick the worker
  count from estimated events × about 30 KB per event.
- **Example sweep:** 200 configs × 10 reps = 2,000 runs. At ~15 s average that's about 8 h
  on one core, or about 2 h with 4–5 workers. Smaller networks are much faster.
- **Biggest lever:** compute sufficient statistics *during* simulation instead of storing
  every event (memory falls from GB to MB, and parallelism rises to all 16 cores). See §4a.

### 4a. Streaming sufficient statistics (approved)
- **What changes:** `simulate_gillespie` gets an optional recorder argument. When given,
  the recorder updates exposures and counts at each event (keyed exactly as
  `compute_exposures_and_counts`, including enriched keys), and the full per-event snapshots
  are not stored. Without it, behavior is unchanged (default).
- **Exactness requirement:** for the same network and seed, the streamed exposures and counts
  must equal `compute_exposures_and_counts(simulate_gillespie(...))` **exactly**
  (bit-for-bit), and the event-time stream must be identical. A regression test checks this
  across the test-suite networks, including enriched and non-homogeneous ones.
- **Invariants preserved:** the same random-number consumption order, log-space Gumbel-max
  selection, rate cache, and regime-boundary clock restarts (CLAUDE.md §6). The recorder only
  *reads* state.
- **Process:** design note → implementation on its own branch → full test suite → sign-off
  before merge.

## 5. Phases

| Phase | Deliverable | Done when |
|---|---|---|
| **0** | Fix verification bugs that would contaminate every run: separation detector over-flagging; MAP NaN at n₁ = 0 | Tests pass; detector no longer auto-switches when the MLE exists |
| **1** | `config` + `design` + `run_one` + Parquet output, serial; reproduces study E exactly | Same numbers as study E for the same seed |
| **2** | Parallel executor with resume; memory-aware workers; (optional) streaming sufficient statistics | 100-run sweep completes; killed sweep resumes |
| **3** | Null edges + detection metrics; pathway / at-event heterogeneity; hidden regimes and frailty | Reproduces the pathway ablation (1.83) and shared-condition (2.1) results as suite configs |
| **4** | `aggregate`: MC SEs, meta-regression, plots; a "report" notebook generated from any sweep | One command gives tables and figures for a sweep |
| **5** | Bayesian estimator plugged in; SBC sweeps | Rank histograms pass for the assumed model |
| **6** | Posterior-predictive checks against a real log | Predictive summaries for one dataset |
| **7** | **GPU mode** (after CPU is complete): (a) batched *exact* Gillespie across many replications (each replication advances one event per step, no tau-leaping), using the same log-space Gumbel-max selection; (b) batched IRLS for thousands of GLMs; (c) GPU MCMC for Aim 2 | (a) distributions of counts and estimates match the CPU across seeds (statistical equivalence; not bit-identical, since the RNGs differ); measured speedup reported |

**GPU notes:** the machine has an RTX 5060 Ti (16 GB). PyTorch or JAX for CUDA is not yet
installed in the project environment; confirm the CUDA build supports this GPU first. A
single trajectory gains little on GPU (Gillespie is sequential). The win is many
replications at once, batched estimation, and HMC.

**Validation for every phase:** the suite must reproduce the three verified results as
configs (pathway ablation 1.83 / SE 0.008; shared condition 2.09; identifiability example).
That is the regression test that the suite is correct.

## 6. First sweep to run (once Phase 3 works)
"Where does identifiability break?"
- **Factors:** `n_components` ∈ {25, 75, 150}; `max_in` ∈ {2, 4, 6}; `T_max` ∈ {500, 2000,
  10000}; trigger occupancy (low / medium / high via repair rates); `null_edge_frac` = 0.3.
- **Size:** 3 × 3 × 3 × 3 = 81 configs × 10 reps = 810 runs (a few hours).
- **Outputs:** RMSE, coverage and FPR vs. informative events; share of identifiable
  parameters; the meta-regression.

This maps directly onto research-plan Aims 1 and 3.

## Still open (for discussion with the advisor)
1. Which hard-identifiability families are most relevant to the target applications?
2. Whether the pathway-stratified estimator should be generalized to multiple parents before
   or after the first sweep.

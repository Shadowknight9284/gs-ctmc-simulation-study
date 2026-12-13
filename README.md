# GS-CTMC simulation study

Code, data and scripts for the paper

> P. Tikkawar. *Graph-Structured Continuous-Time Markov Chains with Event-Triggered Memory: Exact Simulation and a Simulation Study of When Coupling Can Be Recovered.* Preprint, 2026.

The paper is in [`paper/simulation_study.pdf`](paper/simulation_study.pdf). Its Appendix A lists the command that produces every number, table and figure.

The model, simulator and estimators are also released as a maintained library, **ectbn** (`pip install ectbn`, [github.com/Shadowknight9284/ectbn](https://github.com/Shadowknight9284/ectbn), DOI [10.5281/zenodo.24706835](https://doi.org/10.5281/zenodo.24706835)). This repository holds the research package `ctmc_network` exactly as it was used for the paper.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/
```

## Reproducing the paper

```bash
# Main sweeps (about 4 minutes each with 8 workers)
python -m ctmc_network.experiments.suite run sweeps/sim_study_structure.yaml --out output/suite/sim_study_structure --workers 8
python -m ctmc_network.experiments.suite run sweeps/sim_study_nulls.yaml --out output/suite/sim_study_nulls --workers 8

# Tables, figures and quoted numbers
python paper/scripts/sim_study_results.py

# Exactness checks
python simulation_studies/run_study_exact.py
python paper/scripts/five_component_check.py

# Build the paper
cd paper && latexmk -pdf simulation_study.tex
```

The per-parameter files (`params.csv`) from the sweeps are large and are not committed; the run summaries (`runs.csv`) and HTML reports are. A quick demo sweep runs in seconds:

```bash
python -m ctmc_network.experiments.suite run sweeps/demo.yaml --out output/suite/demo --workers 4
```

## Layout

| Path | Contents |
| --- | --- |
| `src/ctmc_network/` | Model, exact Gillespie simulator, estimators, validation tests, simulation suite |
| `tests/` | Automated tests |
| `sweeps/` | YAML configurations for the simulation study |
| `simulation_studies/` | Exactness checks, ablations and the 150-component study |
| `paper/` | Paper source, scripts, tables and figures |
| `output/` | Committed results used in the paper |

## License

MIT. See [`LICENSE`](LICENSE).

"""
Simulation suite: hyperparameter sweeps over random GS-CTMC networks with
estimation-recovery metrics and an HTML visualizer.

    python -m ctmc_network.experiments.suite run sweeps/example.yaml --out output/suite/example --workers 4
    python -m ctmc_network.experiments.suite report output/suite/example

See docs/SIM_SUITE_PLAN.md.
"""
from ctmc_network.experiments.suite.config import RunSpec, expand_sweep
from ctmc_network.experiments.suite.run import run_one
from ctmc_network.experiments.suite.execute import run_sweep, aggregate, run_metrics
from ctmc_network.experiments.suite.report import build_report

__all__ = ["RunSpec", "expand_sweep", "run_one", "run_sweep", "aggregate", "run_metrics", "build_report"]

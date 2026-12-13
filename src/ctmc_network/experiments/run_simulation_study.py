"""
Main entry point for running the comprehensive GS-CTMC simulation studies.

Generates the hyperparameter grid, runs replications, calculates diagnostics,
saves results to a CSV, and outputs a formatted report summary.
"""

import os
import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure ctmc_network is on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from ctmc_network.experiments.scenario_config import generate_scenario_grid
from ctmc_network.experiments.study_runner import run_study_grid


def run_study(args):
    print("=" * 70)
    print("        GS-CTMC COMPREHENSIVE SIMULATION STUDY RUNNER")
    print("=" * 70)

    # Parse list parameters
    n_nodes_list = [int(x) for x in args.n_nodes.split(",")] if args.n_nodes else [3, 6, 10]
    graph_types = args.graph_types.split(",") if args.graph_types else ['sparse', 'medium', 'fully_connected']
    volatilities = args.volatilities.split(",") if args.volatilities else ['low', 'medium', 'high']

    print(f"Grid Parameters:")
    print(f"  - Node Counts:   {n_nodes_list}")
    print(f"  - Graph Types:   {graph_types}")
    print(f"  - Volatilities:  {volatilities}")
    print(f"  - Replications:  {args.replications}")
    print(f"  - T_max:         {args.T_max}")
    print(f"  - Warm-up:       {args.warmup}")
    print(f"  - Workers:       {args.n_workers}")
    print("-" * 70)

    # Generate configs
    configs = generate_scenario_grid(
        n_nodes_list=n_nodes_list,
        graph_types=graph_types,
        volatilities=volatilities,
        T_max=args.T_max,
        warmup=args.warmup,
        n_replications=args.replications,
        structure_function=args.structure_function
    )

    print(f"Generated {len(configs)} scenario configurations.")
    print("Starting simulation grid run...")

    # Run study grid
    df = run_study_grid(configs, n_workers=args.n_workers)

    # Ensure output directory exists
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "simulation_study_results.csv"

    # Save results
    df.to_csv(csv_path, index=False)
    print("-" * 70)
    print(f"Results saved to: {csv_path}")

    # Generate beautiful text report
    report_path = output_dir / "simulation_study_report.txt"
    with open(report_path, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("               GS-CTMC SIMULATION STUDY AGGREGATE SUMMARY\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"Scenarios Run:   {len(df)}\n")
        f.write(f"Total Replications: {len(df) * args.replications}\n")
        f.write(f"Parameters:\n")
        f.write(f"  - Node Counts:   {n_nodes_list}\n")
        f.write(f"  - Graph Types:   {graph_types}\n")
        f.write(f"  - Volatilities:  {volatilities}\n")
        f.write(f"  - T_max:         {args.T_max}\n")
        f.write(f"  - Warmup:        {args.warmup}\n\n")

        # Table 1: Availability and pseudo-absorption by volatility
        f.write("-" * 80 + "\n")
        f.write("Summary by Volatility Regime:\n")
        f.write("-" * 80 + "\n")
        by_vol = df.groupby("volatility").agg(
            system_avail_mean=("system_availability_mean", "mean"),
            pseudo_absorbing_frac=("pseudo_absorbing_fraction", "mean"),
            event_rate_mean=("event_rate_mean", "mean"),
            transitions_mean=("transition_count_mean", "mean")
        )
        f.write(by_vol.to_string())
        f.write("\n\n")

        # Table 2: Availability and pseudo-absorption by Graph Type
        f.write("-" * 80 + "\n")
        f.write("Summary by Graph Sparsity Type:\n")
        f.write("-" * 80 + "\n")
        by_graph = df.groupby("graph_type").agg(
            system_avail_mean=("system_availability_mean", "mean"),
            pseudo_absorbing_frac=("pseudo_absorbing_fraction", "mean"),
            event_rate_mean=("event_rate_mean", "mean")
        )
        f.write(by_graph.to_string())
        f.write("\n\n")

        # Table 3: Summary by Node Count
        f.write("-" * 80 + "\n")
        f.write("Summary by Node Count:\n")
        f.write("-" * 80 + "\n")
        by_nodes = df.groupby("n_nodes").agg(
            system_avail_mean=("system_availability_mean", "mean"),
            pseudo_absorbing_frac=("pseudo_absorbing_fraction", "mean"),
            event_rate_mean=("event_rate_mean", "mean")
        )
        f.write(by_nodes.to_string())
        f.write("\n\n")

        # Detailed Scenarios Table
        f.write("=" * 80 + "\n")
        f.write("                         DETAILED SCENARIO METRICS\n")
        f.write("=" * 80 + "\n")
        detailed_cols = [
            "n_nodes", "graph_type", "volatility",
            "system_availability_mean", "pseudo_absorbing_fraction",
            "event_rate_mean", "transition_count_mean"
        ]
        f.write(df[detailed_cols].to_string(index=False))
        f.write("\n")

    print(f"Detailed summary report written to: {report_path}")

    # Print a quick preview of results to stdout
    print("\n" + "=" * 70)
    print("                  SUMMARY PREVIEW BY VOLATILITY REGIME")
    print("=" * 70)
    print(by_vol)
    print("=" * 70)
    print("Simulation study completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GS-CTMC Simulation Study Runner")
    parser.add_argument("--n_nodes", type=str, default="3,6,10",
                        help="Comma-separated list of component counts (default: '3,6,10')")
    parser.add_argument("--graph_types", type=str, default="sparse,medium,fully_connected",
                        help="Comma-separated list of graph types (default: 'sparse,medium,fully_connected')")
    parser.add_argument("--volatilities", type=str, default="low,medium,high",
                        help="Comma-separated list of volatilities (default: 'low,medium,high')")
    parser.add_argument("--replications", type=int, default=3,
                        help="Number of Monte Carlo replications per scenario (default: 3)")
    parser.add_argument("--T_max", type=float, default=1000.0,
                        help="Simulation time horizon (default: 1000.0)")
    parser.add_argument("--warmup", type=float, default=50.0,
                        help="Simulation warm-up period (default: 50.0)")
    parser.add_argument("--n_workers", type=int, default=1,
                        help="Number of parallel processes (default: 1)")
    parser.add_argument("--structure_function", type=str, default="series",
                        help="System structure function: 'series' or 'parallel' (default: 'series')")
    parser.add_argument("--output_dir", type=str, default="output",
                        help="Output directory for CSV and text reports (default: 'output')")

    args = parser.parse_args()
    run_study(args)

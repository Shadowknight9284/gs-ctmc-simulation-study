"""
Simulation study runner for GS-CTMC experiments.

Provides:
  - simulate_scenario: build a network from ScenarioConfig, run replications,
    and return aggregated diagnostics.
  - run_study_grid: run all scenarios in a grid and return a summary DataFrame.
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Dict
from ctmc_network.core.component import Component
from ctmc_network.core.network import Network
from ctmc_network.simulation.gillespie import simulate_gillespie
from ctmc_network.experiments.scenario_config import ScenarioConfig
from ctmc_network.experiments.generators import (
    generate_baseline_Q,
    generate_graph,
    generate_tensor,
)
from ctmc_network.experiments.diagnostics import (
    compute_replication_diagnostics,
    aggregate_diagnostics,
)


def _build_network(config: ScenarioConfig, rng: np.random.Generator) -> Network:
    """
    Build a Network from a ScenarioConfig using random generators.

    Parameters
    ----------
    config : ScenarioConfig
        Scenario configuration.
    rng : np.random.Generator
        Seeded random number generator.

    Returns
    -------
    Network
        Fully configured network with components and dependency edges.
    """
    net = Network()

    # Generate components
    component_ids = [f"C{i}" for i in range(config.n_nodes)]
    n_states_list = []

    for cid in component_ids:
        # Draw state count from range (currently always 2)
        m = rng.integers(config.n_states_range[0], config.n_states_range[1] + 1)
        n_states_list.append(m)

        Q = generate_baseline_Q(m, config.volatility, rng)
        comp = Component(
            component_id=cid,
            Q=Q,
            trigger_states={1},  # state 1 is always the "failed" trigger state
            state_labels=[f'state_{s}' for s in range(m)],
            initial_state=0,
        )
        net.add_component(comp)

    # Generate graph edges
    edge_list = generate_graph(config.n_nodes, config.graph_type, rng)

    # Add dependency edges with 5D coupling tensors
    for src_idx, tgt_idx in edge_list:
        src_id = component_ids[src_idx]
        tgt_id = component_ids[tgt_idx]
        m_src = n_states_list[src_idx]
        m_tgt = n_states_list[tgt_idx]

        theta = generate_tensor(m_src, m_tgt, config.volatility, rng)
        net.add_dependency(src_id, tgt_id, theta)

    return net


def simulate_scenario(config: ScenarioConfig) -> dict:
    """
    Build a network from a ScenarioConfig, run n_replications, and return
    aggregated diagnostics.

    Parameters
    ----------
    config : ScenarioConfig
        Full scenario specification including network size, graph type,
        volatility regime, and simulation parameters.

    Returns
    -------
    dict
        Aggregated diagnostics with scenario metadata. Keys include:
        - 'name', 'n_nodes', 'graph_type', 'volatility' (scenario identifiers)
        - 'system_availability_mean', 'system_availability_std', etc.
        - 'pseudo_absorbing_fraction'
        - 'mixing_diagnostic_mean'
        - 'transition_count_mean', 'event_rate_mean'
    """
    # Master RNG for network construction (deterministic from config.seed)
    master_rng = np.random.default_rng(config.seed)

    # Build the network (same network across all replications)
    net = _build_network(config, master_rng)

    component_ids = list(net.components.keys())
    replication_results = []

    for rep in range(config.n_replications):
        # Each replication gets a unique, deterministic seed
        rep_seed = config.seed + 1_000_000 + rep

        # Run simulation
        traj = simulate_gillespie(
            net,
            T_max=config.T_max,
            warmup=config.warmup,
            seed=rep_seed,
            max_events=10_000_000,
        )

        # Compute per-replication diagnostics
        diag = compute_replication_diagnostics(
            trajectory=traj,
            component_ids=component_ids,
        )
        replication_results.append(diag)

    # Aggregate across replications
    aggregated = aggregate_diagnostics(replication_results, component_ids)

    # Attach scenario metadata
    result = {
        'name': config.name,
        'n_nodes': config.n_nodes,
        'graph_type': config.graph_type,
        'volatility': config.volatility,
        'structure_function': config.structure_function,
        'T_max': config.T_max,
        'warmup': config.warmup,
        'n_replications': config.n_replications,
        'seed': config.seed,
    }
    result.update(aggregated)

    return result


def _flatten_result(result: dict) -> dict:
    """
    Flatten a scenario result dict into a single-level dict suitable
    for DataFrame construction.

    Nested dicts (component_availability_mean, etc.) are expanded into
    separate columns.
    """
    flat = {}
    for key, value in result.items():
        if isinstance(value, dict):
            for sub_key, sub_val in value.items():
                flat[f"{key}__{sub_key}"] = sub_val
        elif isinstance(value, tuple):
            # CI tuples
            flat[f"{key}_lower"] = value[0]
            flat[f"{key}_upper"] = value[1]
        else:
            flat[key] = value
    return flat


def run_study_grid(
    configs: List[ScenarioConfig],
    n_workers: int = 1,
) -> pd.DataFrame:
    """
    Run simulate_scenario on each config and return a summary DataFrame.

    Parameters
    ----------
    configs : list of ScenarioConfig
        All scenarios to run.
    n_workers : int
        Number of parallel workers. If > 1, uses multiprocessing
        across scenarios. Default: 1 (sequential).

    Returns
    -------
    pd.DataFrame
        One row per scenario with flattened diagnostics.
    """
    if n_workers > 1:
        from multiprocessing import Pool
        with Pool(n_workers) as pool:
            results = pool.map(simulate_scenario, configs)
    else:
        results = []
        for i, config in enumerate(configs):
            print(f"  [{i+1}/{len(configs)}] Running {config.name}...")
            result = simulate_scenario(config)
            sa = result.get('system_availability_mean', 'N/A')
            pf = result.get('pseudo_absorbing_fraction', 'N/A')
            print(f"           System Avail={sa:.4f}, Pseudo-absorbing={pf:.1%}")
            results.append(result)

    # Flatten nested dicts and build DataFrame
    flat_results = [_flatten_result(r) for r in results]
    df = pd.DataFrame(flat_results)

    return df

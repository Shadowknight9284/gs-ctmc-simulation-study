"""
Batch simulation runner for Monte Carlo experiments.

Runs N independent replications in parallel using multiprocessing.
Collects availability statistics with confidence intervals.

Key changes (Round 3):
  - warmup parameter passed through to simulate_gillespie
  - cascade detection restricted to valid_edges (model edges only)
  - availability computed over [warmup, T_max] only
"""

import numpy as np
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple, FrozenSet
from ctmc_network.core.network import Network
from ctmc_network.simulation.gillespie import simulate_gillespie
from ctmc_network.simulation.trajectory import Trajectory


def _run_one(args: tuple) -> dict:
    """Worker function for multiprocessing Pool."""
    network_dict, T_max, warmup, valid_edges_list, seed = args
    network = Network.from_dict(network_dict)
    traj = simulate_gillespie(network, T_max=T_max, warmup=warmup, seed=seed)
    valid_edges = frozenset(valid_edges_list) if valid_edges_list else None
    return {
        'system_avail': traj.system_availability(),
        'component_avail': {
            cid: traj.component_availability(cid)
            for cid in traj.component_ids
        },
        'n_events': len(traj.events) - 1,
        'cascades': traj.detect_cascades(
            trigger_states={cid: {1} for cid in traj.component_ids},
            valid_edges=valid_edges,
            time_window=1.0,   # 1-day cascade detection window (FIX-M2)
        ),
    }


def run_batch(
    network: Network,
    T_max: float,
    n_replications: int = 10_000,
    n_workers: int = 4,
    base_seed: int = 42,
    warmup: float = 0.0,
    valid_edges: Optional[FrozenSet[Tuple[str, str]]] = None,
) -> Dict:
    """
    Run N independent Monte Carlo replications and aggregate results.

    Parameters
    ----------
    network : Network
    T_max : float
        Simulation horizon per replication.
    n_replications : int
        Number of independent runs.
    n_workers : int
        Number of parallel workers (uses multiprocessing.Pool).
    base_seed : int
        Seeds are base_seed + replication_index for reproducibility.
    warmup : float
        Warm-up period to exclude from availability statistics.
        Passed through to simulate_gillespie (see its docstring).
        Recommended: 50.0 days for the five-component example.
    valid_edges : frozenset of (str, str), optional
        If provided, cascade rates are computed only for these model edges.
        Prevents conflating co-failure correlation with causal cascade rates.

    Returns
    -------
    dict with keys:
        'system_avail_mean' : float
        'system_avail_ci95' : (float, float)   # 95% CI
        'component_avail_mean' : dict {str: float}
        'component_avail_ci95' : dict {str: (float, float)}
        'cascade_rate_per_100_days' : dict {(src,tgt): float}
        'raw_results' : list of per-replication dicts
    """
    net_dict = network.to_dict()
    valid_edges_list = list(valid_edges) if valid_edges else []
    args_list = [
        (net_dict, T_max, warmup, valid_edges_list, base_seed + i)
        for i in range(n_replications)
    ]

    with Pool(n_workers) as pool:
        results = pool.map(_run_one, args_list)

    # Aggregate system availability
    sys_avails = np.array([r['system_avail'] for r in results])
    sys_mean = sys_avails.mean()
    sys_se = sys_avails.std(ddof=1) / np.sqrt(n_replications)
    sys_ci = (sys_mean - 1.96 * sys_se, sys_mean + 1.96 * sys_se)

    # Aggregate component availability
    comp_ids = list(results[0]['component_avail'].keys())
    comp_avail_mean = {}
    comp_avail_ci = {}
    for cid in comp_ids:
        vals = np.array([r['component_avail'][cid] for r in results])
        mu = vals.mean()
        se = vals.std(ddof=1) / np.sqrt(n_replications)
        comp_avail_mean[cid] = mu
        comp_avail_ci[cid] = (mu - 1.96 * se, mu + 1.96 * se)

    # Cascade rate per 100 days (model edges only — FIX-M2)
    effective_duration = T_max - warmup  # statistics window [warmup, T_max]
    cascade_counts: Dict[Tuple[str, str], int] = {}
    for r in results:
        for c in r['cascades']:
            key = (c['source_id'], c['target_id'])
            cascade_counts[key] = cascade_counts.get(key, 0) + 1
    cascade_rate = {
        key: (count / n_replications) / effective_duration * 100
        for key, count in cascade_counts.items()
    }

    return {
        'system_avail_mean': sys_mean,
        'system_avail_ci95': sys_ci,
        'component_avail_mean': comp_avail_mean,
        'component_avail_ci95': comp_avail_ci,
        'cascade_rate_per_100_days': cascade_rate,
        'raw_results': results,
    }

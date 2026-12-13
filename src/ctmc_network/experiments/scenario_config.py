"""
Scenario configuration for GS-CTMC simulation studies.

Defines the ScenarioConfig dataclass and a grid generator that builds
all scenario combinations for systematic simulation experiments.
"""

import hashlib
from dataclasses import dataclass
from typing import Tuple, Optional, List


@dataclass
class ScenarioConfig:
    """
    Configuration for a single GS-CTMC simulation scenario.

    Parameters
    ----------
    name : str
        Human-readable label for the scenario.
    n_nodes : int
        Number of components in the network. Typical values: {3, 6, 10}.
    graph_type : str
        Graph sparsity: 'sparse', 'medium', 'dense', or 'fully_connected'.
    volatility : str
        Volatility regime: 'low', 'medium', or 'high'.
    n_states_range : tuple of (int, int)
        (min, max) states per component. For 2-state only, use (2, 2).
    T_max : float
        Simulation time horizon in days.
    warmup : float
        Warm-up period in days (excluded from statistics).
    n_replications : int
        Number of Monte Carlo replications per scenario.
    seed : int
        Base RNG seed for reproducibility.
    structure_function : str
        System structure function: 'series', 'parallel', or 'k_of_n'.
    k_of_n : int or None
        k value for k-of-n structure. None for series/parallel.
    """
    name: str
    n_nodes: int
    graph_type: str
    volatility: str
    n_states_range: Tuple[int, int]
    T_max: float
    warmup: float
    n_replications: int
    seed: int
    structure_function: str
    k_of_n: Optional[int] = None

    def describe(self) -> str:
        """Return a one-line human-readable summary of this scenario."""
        return (
            f"{self.name}: {self.n_nodes} nodes, {self.graph_type} graph, "
            f"{self.volatility} volatility, {self.structure_function} structure, "
            f"T_max={self.T_max}, warmup={self.warmup}, "
            f"reps={self.n_replications}, seed={self.seed}"
        )


def _deterministic_seed(n_nodes: int, graph_type: str, volatility: str) -> int:
    """
    Generate a deterministic seed from scenario parameters.
    Uses SHA-256 hash truncated to 32-bit integer.
    """
    key = f"{n_nodes}_{graph_type}_{volatility}"
    h = hashlib.sha256(key.encode()).hexdigest()
    return int(h[:8], 16)  # 32-bit seed from first 8 hex chars


def generate_scenario_grid(
    n_nodes_list: Optional[List[int]] = None,
    graph_types: Optional[List[str]] = None,
    volatilities: Optional[List[str]] = None,
    n_states_range: Tuple[int, int] = (2, 2),
    T_max: float = 1000.0,
    warmup: float = 50.0,
    n_replications: int = 3,
    structure_function: str = 'series',
) -> List[ScenarioConfig]:
    """
    Generate the full combinatorial grid of simulation scenarios.

    Parameters
    ----------
    n_nodes_list : list of int, optional
        Node counts to include. Default: [3, 6, 10].
    graph_types : list of str, optional
        Graph types to include. Default: ['sparse', 'medium', 'fully_connected'].
    volatilities : list of str, optional
        Volatility regimes. Default: ['low', 'medium', 'high'].
    n_states_range : tuple of (int, int)
        States per component range. Default: (2, 2).
    T_max : float
        Simulation horizon. Default: 1000.0.
    warmup : float
        Warm-up period. Default: 50.0.
    n_replications : int
        Replications per scenario. Default: 3.
    structure_function : str
        System structure function. Default: 'series'.

    Returns
    -------
    list of ScenarioConfig
        All valid scenario configurations.
    """
    if n_nodes_list is None:
        n_nodes_list = [3, 6, 10]
    if graph_types is None:
        graph_types = ['sparse', 'medium', 'fully_connected']
    if volatilities is None:
        volatilities = ['low', 'medium', 'high']

    configs = []
    for n_nodes in n_nodes_list:
        for graph_type in graph_types:
            for volatility in volatilities:
                seed = _deterministic_seed(n_nodes, graph_type, volatility)
                name = f"n{n_nodes}_{graph_type}_{volatility}"
                configs.append(ScenarioConfig(
                    name=name,
                    n_nodes=n_nodes,
                    graph_type=graph_type,
                    volatility=volatility,
                    n_states_range=n_states_range,
                    T_max=T_max,
                    warmup=warmup,
                    n_replications=n_replications,
                    seed=seed,
                    structure_function=structure_function,
                    k_of_n=None,
                ))

    return configs

"""
Random generation helpers for GS-CTMC simulation studies.

Provides functions to generate:
  - Baseline generator matrices Q with volatility-dependent rate ranges
  - Directed graph edge lists with configurable sparsity
  - 5D coupling tensors with volatility-dependent magnitude
"""

import numpy as np
from typing import List, Tuple

# ── Volatility regime parameter mappings ────────────────────────────────────
VOLATILITY_PARAMS = {
    'low': {
        'failure_rate_range': (0.001, 0.01),   # λ₀₁
        'repair_rate_range': (0.5, 2.0),       # λ₁₀
        'coupling_sigma': 0.1,                 # σ for N(0, σ²)
    },
    'medium': {
        'failure_rate_range': (0.01, 0.1),
        'repair_rate_range': (0.1, 1.0),
        'coupling_sigma': 0.5,
    },
    'high': {
        'failure_rate_range': (0.1, 1.0),
        'repair_rate_range': (0.05, 0.5),
        'coupling_sigma': 1.5,
    },
}

# Minimum total rate to ensure ergodicity
MIN_TOTAL_RATE = 0.02


def generate_baseline_Q(
    n_states: int,
    volatility: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate a random baseline CTMC generator matrix.

    For 2-state components:
        Q = [[-λ, λ], [μ, -μ]]
    where λ (failure rate) and μ (repair rate) are drawn from
    volatility-dependent uniform ranges.

    Parameters
    ----------
    n_states : int
        Number of states (currently only 2 is supported).
    volatility : str
        Volatility regime: 'low', 'medium', or 'high'.
    rng : np.random.Generator
        NumPy random number generator.

    Returns
    -------
    np.ndarray, shape (n_states, n_states)
        Valid CTMC generator matrix (rows sum to 0, off-diag >= 0).

    Raises
    ------
    ValueError
        If volatility is not recognized or n_states != 2.
    """
    if volatility not in VOLATILITY_PARAMS:
        raise ValueError(f"Unknown volatility '{volatility}'. Must be one of {list(VOLATILITY_PARAMS.keys())}")
    if n_states != 2:
        raise ValueError(f"Only 2-state components are currently supported, got n_states={n_states}")

    params = VOLATILITY_PARAMS[volatility]
    lam_lo, lam_hi = params['failure_rate_range']
    mu_lo, mu_hi = params['repair_rate_range']

    # Draw rates with ergodicity enforcement
    max_attempts = 100
    for _ in range(max_attempts):
        lam = rng.uniform(lam_lo, lam_hi)
        mu = rng.uniform(mu_lo, mu_hi)
        if lam + mu >= MIN_TOTAL_RATE:
            break
    else:
        # Clip to enforce minimum total rate
        lam = max(lam, MIN_TOTAL_RATE / 2)
        mu = max(mu, MIN_TOTAL_RATE / 2)

    Q = np.array([[-lam, lam], [mu, -mu]])
    return Q


def generate_graph(
    n_nodes: int,
    graph_type: str,
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    """
    Generate a directed graph edge list with configurable sparsity.

    Parameters
    ----------
    n_nodes : int
        Number of nodes.
    graph_type : str
        One of:
        - 'sparse': random tree (n-1 edges) + up to n//2 extra random edges
        - 'medium': target ~2n directed edges
        - 'fully_connected': all n(n-1) directed pairs
    rng : np.random.Generator
        NumPy random number generator.

    Returns
    -------
    list of (int, int)
        Directed edges as (source_index, target_index). No self-loops.

    Raises
    ------
    ValueError
        If graph_type is not recognized.
    """
    if graph_type not in ('sparse', 'medium', 'fully_connected'):
        raise ValueError(f"Unknown graph_type '{graph_type}'. Must be 'sparse', 'medium', or 'fully_connected'.")

    if graph_type == 'fully_connected':
        return [(i, j) for i in range(n_nodes) for j in range(n_nodes) if i != j]

    all_possible = [(i, j) for i in range(n_nodes) for j in range(n_nodes) if i != j]

    if graph_type == 'sparse':
        # Build a random spanning tree using random permutation
        edges = set()
        perm = rng.permutation(n_nodes).tolist()
        for idx in range(1, n_nodes):
            parent = perm[rng.integers(0, idx)]
            child = perm[idx]
            # Random direction
            if rng.random() < 0.5:
                edges.add((parent, child))
            else:
                edges.add((child, parent))

        # Add up to n_nodes // 2 extra random edges
        n_extra = n_nodes // 2
        candidates = [e for e in all_possible if e not in edges]
        if candidates and n_extra > 0:
            n_extra = min(n_extra, len(candidates))
            extra_indices = rng.choice(len(candidates), size=n_extra, replace=False)
            for idx in extra_indices:
                edges.add(candidates[idx])

        return sorted(edges)

    if graph_type == 'medium':
        # Target ~2n edges
        target_edges = min(2 * n_nodes, len(all_possible))

        # Start with a spanning tree for connectivity
        edges = set()
        perm = rng.permutation(n_nodes).tolist()
        for idx in range(1, n_nodes):
            parent = perm[rng.integers(0, idx)]
            child = perm[idx]
            if rng.random() < 0.5:
                edges.add((parent, child))
            else:
                edges.add((child, parent))

        # Add random edges until we reach the target
        candidates = [e for e in all_possible if e not in edges]
        n_extra = target_edges - len(edges)
        if candidates and n_extra > 0:
            n_extra = min(n_extra, len(candidates))
            extra_indices = rng.choice(len(candidates), size=n_extra, replace=False)
            for idx in extra_indices:
                edges.add(candidates[idx])

        return sorted(edges)


def generate_tensor(
    m_src: int,
    m_tgt: int,
    volatility: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate a 5D coupling tensor for one edge.

    The tensor encodes how a parent's state transition affects the
    child's transition rates in the enriched GS-CTMC model.

    Tensor axes: Θ[p, q, k, u, l] where
      - (p, q) = parent's (previous_state, current_state)
      - k = target's state at moment of parent's transition
      - (u, l) = target's (from_state, to_state)

    For 2-state components, we populate the failure-inducing slice:
      Θ[0, 1, k, 0, 1] = θ  for all k
    where θ ~ N(0, σ²) with σ determined by volatility regime.

    Parameters
    ----------
    m_src : int
        Number of states in the source (parent) component.
    m_tgt : int
        Number of states in the target (child) component.
    volatility : str
        Volatility regime: 'low', 'medium', or 'high'.
    rng : np.random.Generator
        NumPy random number generator.

    Returns
    -------
    np.ndarray, shape (m_src, m_src, m_tgt, m_tgt, m_tgt)
        5D coupling tensor. Diagonal entries (u == l) are zero.
    """
    if volatility not in VOLATILITY_PARAMS:
        raise ValueError(f"Unknown volatility '{volatility}'. Must be one of {list(VOLATILITY_PARAMS.keys())}")

    sigma = VOLATILITY_PARAMS[volatility]['coupling_sigma']
    theta = np.zeros((m_src, m_src, m_tgt, m_tgt, m_tgt))

    # Draw a single coupling weight for failure acceleration
    weight = rng.normal(0.0, sigma)

    # Populate the failure-inducing slice:
    # When parent transitions 0→1, target's 0→1 rate is scaled by exp(weight)
    # This applies regardless of target's state at the parent event time (all k)
    for k in range(m_tgt):
        theta[0, 1, k, 0, 1] = weight

    # Ensure diagonal entries are zero (no self-transition coupling)
    for p in range(m_src):
        for q in range(m_src):
            for k in range(m_tgt):
                for u in range(m_tgt):
                    theta[p, q, k, u, u] = 0.0

    return theta

"""
Graph families, component generators, coupling tensors, and null-edge
candidates for the simulation suite.

Families span easy to hard identifiability (see docs/SIM_SUITE_PLAN.md):
  random_dag : parents drawn uniformly from earlier nodes (rarely co-active)
  layered    : nodes in layers; parents from the previous layer (co-activation
               through shared upstream layers)
  hub        : a few hubs are parents of many nodes (correlated downstream)
  chain      : long chains with occasional cross-links (rare activation at depth)
  sibling    : parents of a node are themselves children of a common
               grandparent, so they tend to be active together (collinear)
All families respect max_in / max_out and are acyclic.
"""
from __future__ import annotations

import numpy as np

from ctmc_network.core.component import Component
from ctmc_network.core.network import Network
from ctmc_network.experiments.suite.config import ACTIVITY, RunSpec


def _ids(n):
    return [f"C{i:03d}" for i in range(n)]


def _add(edges, outdeg, indeg, p, c, spec):
    if p == c or (p, c) in edges or outdeg[p] >= spec.max_out or indeg[c] >= spec.max_in:
        return False
    edges.add((p, c)); outdeg[p] += 1; indeg[c] += 1
    return True


def build_graph(spec: RunSpec, rng: np.random.Generator) -> list[tuple[int, int]]:
    n = spec.n_components
    edges: set[tuple[int, int]] = set()
    outdeg = np.zeros(n, int); indeg = np.zeros(n, int)
    fam = spec.family
    if fam == "random_dag":
        for j in range(1, n):
            want = int(rng.integers(0, spec.max_in + 1))
            for p in rng.permutation(j)[: want * 2]:
                if indeg[j] >= want:
                    break
                _add(edges, outdeg, indeg, int(p), j, spec)
    elif fam == "layered":
        L = max(3, int(round(np.sqrt(n) / 1.5)))
        layer = np.sort(rng.integers(0, L, size=n)); layer[0] = 0
        for j in range(n):
            prev = np.where(layer == layer[j] - 1)[0]
            if len(prev):
                for p in rng.permutation(prev)[: int(rng.integers(1, spec.max_in + 1))]:
                    _add(edges, outdeg, indeg, int(p), j, spec)
    elif fam == "hub":
        n_hubs = max(2, n // 12)
        for j in range(n_hubs, n):
            for h in rng.permutation(n_hubs)[: int(rng.integers(1, 3))]:
                _add(edges, outdeg, indeg, int(h), j, spec)
            for p in rng.permutation(np.arange(n_hubs, j))[: int(rng.integers(0, 3))]:
                _add(edges, outdeg, indeg, int(p), j, spec)
    elif fam == "chain":
        n_chains = max(1, n // 15)
        for j in range(n_chains, n):
            _add(edges, outdeg, indeg, j - n_chains, j, spec)
            if rng.random() < 0.3 and j - n_chains - 1 >= 0:
                _add(edges, outdeg, indeg, int(rng.integers(0, j - n_chains)), j, spec)
    elif fam == "sibling":
        n_gp = max(2, n // 10)
        gp_children: dict[int, list[int]] = {g: [] for g in range(n_gp)}
        mid = list(range(n_gp, n_gp + (n - n_gp) // 2))
        for m in mid:
            g = int(rng.integers(0, n_gp))
            if _add(edges, outdeg, indeg, g, m, spec):
                gp_children[g].append(m)
        for j in range(n_gp + len(mid), n):
            g = int(rng.integers(0, n_gp))
            sibs = gp_children[g] or mid
            for p in rng.permutation(sibs)[: int(rng.integers(2, spec.max_in + 1))]:
                _add(edges, outdeg, indeg, int(p), j, spec)
    return sorted(edges)


def build_network(spec: RunSpec, rng: np.random.Generator):
    """Network, true theta per edge (dict), number of states per component."""
    n = spec.n_components
    ids = _ids(n)
    deg_r, rep_r, par_r = ACTIVITY[spec.activity]
    K = rng.integers(spec.min_states, spec.max_states + 1, size=n)
    net = Network()
    for i, c in enumerate(ids):
        k = int(K[i])
        Q = np.zeros((k, k))
        for s in range(k - 1):
            Q[s, s + 1] = rng.uniform(*deg_r)
            if s > 0:
                Q[s, 0] = rng.uniform(*par_r)
        if spec.pathway_delta > 0 and k >= 3:
            Q[0, k - 1] += spec.sudden_fail_rate   # sudden failure pathway
        Q[k - 1, 0] = rng.uniform(*rep_r)
        np.fill_diagonal(Q, -Q.sum(axis=1))
        net.add_component(Component(c, Q, trigger_states={k - 1}))
    edges = build_graph(spec, rng)
    theta = {}
    for p, c in edges:
        kp, kc = int(K[p]), int(K[c])
        th = float(rng.uniform(spec.theta_low, spec.theta_high))
        T = np.zeros((kp, kp, kc, kc, kc))
        if spec.pathway_delta > 0 and kp >= 3:
            sudden, gradual = th + spec.pathway_delta / 2, th - spec.pathway_delta / 2
            for s in range(kc - 1):
                T[0, kp - 1, :, s, s + 1] = sudden
                T[kp - 2, kp - 1, :, s, s + 1] = gradual
            theta[(ids[p], ids[c])] = {"theta": th, "sudden": sudden, "gradual": gradual}
        else:
            for s in range(kc - 1):
                T[:, kp - 1, :, s, s + 1] = th
            theta[(ids[p], ids[c])] = {"theta": th}
        net.add_dependency(ids[p], ids[c], T)
    return net, theta, {ids[i]: int(K[i]) for i in range(n)}


def null_candidates(net: Network, spec: RunSpec, rng: np.random.Generator) -> dict[str, list[tuple[str, str]]]:
    """
    For each child, extra candidate parents with true theta = 0, as
    (candidate_id, kind) with kind in {"random", "hard"}. Hard nulls are
    siblings (other children of the child's parents) or grandparents.
    """
    ids = list(net.components)
    children: dict[str, set[str]] = {c: set() for c in ids}
    for c in ids:
        for p in net.parents[c]:
            children[p].add(c)
    out: dict[str, list[tuple[str, str]]] = {}
    for c in ids:
        true = set(net.parents[c])
        if not true or spec.null_edge_frac == 0:
            out[c] = []
            continue
        n_null = max(1, int(round(len(true) * spec.null_edge_frac / (1 - spec.null_edge_frac))))
        n_hard = int(round(n_null * spec.hard_null_share))
        hard_pool = set()
        for p in true:
            hard_pool |= children[p]           # siblings
            hard_pool |= set(net.parents[p])   # grandparents
        hard_pool -= true | {c}
        hard = list(rng.permutation(sorted(hard_pool))[:n_hard]) if hard_pool else []
        rand_pool = sorted(set(ids) - true - {c} - set(hard))
        n_rand = n_null - len(hard)
        rand = list(rng.permutation(rand_pool)[:n_rand]) if rand_pool else []
        out[c] = [(h, "hard") for h in hard] + [(r, "random") for r in rand]
    return out

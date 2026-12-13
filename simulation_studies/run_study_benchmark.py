"""
Study E: wall-clock benchmark of the lazy-recomputation Gillespie
simulator against a full-recompute-every-step reference implementation,
on the same 55-node power grid topology used in Study C.

This directly substantiates Section 4.4's "Computational Optimisations"
claim (lazy recomputation: only rates of components in the child set are
recomputed after a transition) with real timing data, rather than only
the asymptotic O(children) vs O(n) argument. It does NOT benchmark the
Next Reaction Method (Section 4.2): that method is discussed in the
paper only for its asymptotic properties per Gibson & Bruck (2000) and
is not implemented in this codebase, so no empirical comparison against
it is possible here - the paper is updated to say so explicitly rather
than implying it was tested.

The full-recompute reference implementation
(`_naive_simulate_gillespie`) is the same one
`tests/test_simulation.py::test_incremental_rate_cache_matches_naive_full_recompute`
already uses to verify the two are bit-for-bit equivalent in output; this
script times them instead of just diffing their event streams.
"""
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tests")))

from ctmc_network.simulation.gillespie import simulate_gillespie
from test_simulation import _naive_simulate_gillespie  # reference full-recompute implementation

from run_study_large_scale import generate_realistic_graph, assign_realistic_parameters, build_network_from_truth


def run_benchmark(seed: int = 303, T_max: float = 2000.0, n_reps: int = 5):
    print("=" * 70)
    print("STUDY E: WALL-CLOCK BENCHMARK - lazy-recompute vs full-recompute")
    print("=" * 70)

    node_types, graph_edges = generate_realistic_graph()
    Q_true, Theta_true = assign_realistic_parameters(node_types, graph_edges, seed=seed)
    print(f"Network: {len(node_types)} nodes, {len(graph_edges)} coupling edges")
    print(f"Replications: {n_reps}, T_max={T_max} days per replication\n")

    fast_times, naive_times = [], []
    for m in range(n_reps):
        rep_seed = seed + 3_000_000 + m

        net_fast = build_network_from_truth(Q_true, Theta_true, graph_edges)
        t0 = time.perf_counter()
        traj_fast = simulate_gillespie(net_fast, T_max=T_max, warmup=0.0, seed=rep_seed)
        t_fast = time.perf_counter() - t0
        fast_times.append(t_fast)

        net_naive = build_network_from_truth(Q_true, Theta_true, graph_edges)
        t0 = time.perf_counter()
        traj_naive = _naive_simulate_gillespie(net_naive, T_max=T_max, warmup=0.0, seed=rep_seed)
        t_naive = time.perf_counter() - t0
        naive_times.append(t_naive)

        assert len(traj_fast.events) == len(traj_naive.events), (
            f"Event count mismatch at rep {m}: fast={len(traj_fast.events)}, "
            f"naive={len(traj_naive.events)} - lazy cache is NOT reproducing full recompute"
        )
        n_events = len(traj_fast.events)
        speedup = t_naive / t_fast if t_fast > 0 else float("inf")
        print(f"  rep {m}: {n_events} events -- lazy: {t_fast:.3f}s, naive: {t_naive:.3f}s, "
              f"speedup: {speedup:.2f}x")

    mean_fast = sum(fast_times) / len(fast_times)
    mean_naive = sum(naive_times) / len(naive_times)
    print(f"\nMean lazy-recompute time:  {mean_fast:.3f}s")
    print(f"Mean full-recompute time:  {mean_naive:.3f}s")
    print(f"Mean speedup:               {mean_naive/mean_fast:.2f}x")
    return mean_fast, mean_naive


if __name__ == "__main__":
    run_benchmark()

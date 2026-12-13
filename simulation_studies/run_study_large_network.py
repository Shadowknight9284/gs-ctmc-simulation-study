"""
Study E: large random network - scalability and estimation recovery.

Random network of N components (default 150), each a K-state degradation ladder
(K drawn from {3, 4, 5}): 0 = healthy ... K-1 = failed.
  - k -> k+1 (degradation) at rate U(0.01, 0.05)/day
  - K-1 -> 0 (repair from failed) at rate U(0.3, 1.0)/day
  - k -> 0 for intermediate k (partial repair) at rate U(0.05, 0.2)/day
Directed graph with in-degree <= MAX_IN and out-degree <= MAX_OUT (default 6/6);
acyclic unless --feedback_frac > 0.
Coupling (current-state, scalar per edge): while a parent is FAILED, every
degradation step k -> k+1 of the child is multiplied by exp(theta),
theta ~ U(0.3, 1.0) per edge.

Estimation: for each (child, k -> k+1), the package's multi-parent Poisson GLM
(estimate_theta_multi_parent) fits all of the child's parents jointly, with the
intercept giving the baseline rate. We report bias, RMSE, Wald-interval coverage,
and baseline-rate recovery, broken down by number of parents and event count.

Memory note: Trajectory stores full state copies per event (~50 KB/event at
N=150), so the horizon is chosen to keep events in the low hundreds of thousands.
"""
import argparse
import json
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ctmc_network.core.component import Component  # noqa: E402
from ctmc_network.core.network import Network  # noqa: E402
from ctmc_network.simulation.gillespie import simulate_gillespie  # noqa: E402
from ctmc_network.estimation.data_prep import compute_exposures_and_counts  # noqa: E402
from ctmc_network.estimation.theta_estimator import FirthConvergenceWarning, estimate_theta_multi_parent  # noqa: E402


def build(n, max_in, max_out, feedback_frac, seed, trigger="top2", repair=(0.3, 1.0), partial=(0.05, 0.2)):
    rng = np.random.default_rng(seed)
    K = rng.integers(3, 6, size=n)  # 3..5 states
    Qs = {}
    for i in range(n):
        k = int(K[i])
        Q = np.zeros((k, k))
        for s in range(k - 1):
            Q[s, s + 1] = rng.uniform(0.01, 0.05)
            if s > 0:
                Q[s, 0] = rng.uniform(*partial)
        Q[k - 1, 0] = rng.uniform(*repair)
        np.fill_diagonal(Q, -Q.sum(axis=1))
        Qs[f"C{i:03d}"] = Q
    ids = list(Qs)
    out_deg = {c: 0 for c in ids}
    edges = []
    for j in range(1, n):
        want = int(rng.integers(0, max_in + 1))
        pool = [ids[i] for i in range(j) if out_deg[ids[i]] < max_out]
        if feedback_frac > 0:
            later = [ids[i] for i in range(j + 1, n) if out_deg[ids[i]] < max_out]
            n_fb = int(rng.binomial(want, feedback_frac))
            pool_fb = list(rng.choice(later, size=min(n_fb, len(later)), replace=False)) if later and n_fb else []
        else:
            pool_fb = []
        k_fwd = min(want - len(pool_fb), len(pool))
        chosen = list(rng.choice(pool, size=k_fwd, replace=False)) if k_fwd > 0 else []
        for p in chosen + pool_fb:
            edges.append((p, ids[j], float(rng.uniform(0.3, 1.0))))
            out_deg[p] += 1
    net = Network()
    for c, Q in Qs.items():
        k = Q.shape[0]
        trig = {k - 1} if trigger == "failed" else {k - 2, k - 1}
        net.add_component(Component(c, Q, trigger_states=trig))
    for p, c, th in edges:
        kt = Qs[c].shape[0]
        T2 = np.zeros((kt, kt))
        for s in range(kt - 1):
            T2[s, s + 1] = th
        net.add_dependency(p, c, T2)
    return net, Qs, edges


def estimate(net, Qs, edges, trajs):
    exposures, counts = compute_exposures_and_counts(net, trajs)
    true_theta = {(p, c): th for p, c, th in edges}
    rows = []
    for c, Q in Qs.items():
        parents = net.parents[c]
        if not parents:
            continue
        for s in range(Q.shape[0] - 1):
            cnt = {a: v for (k, l, a), v in counts[c].items() if (k, l) == (s, s + 1)}
            exp_ = {a: v for (k, a), v in exposures[c].items() if k == s}
            n_events = int(sum(cnt.values()))
            if not any(v > 0 for v in exp_.values()):
                # The child never sat in state s while observed: nothing to estimate.
                rows.append({"child": c, "step": s, "status": "no_exposure", "n_events": n_events})
                continue
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    th, se, qh, qse = estimate_theta_multi_parent(cnt, exp_, len(parents), s, s + 1)
                    status = "firth_autoswitch" if any("separation" in str(x.message).lower() for x in w) else "mle"
                    firth_warning = any(issubclass(x.category, FirthConvergenceWarning) for x in w)
                except Exception as ex:  # noqa: BLE001
                    rows.append({"child": c, "step": s, "status": f"fail:{type(ex).__name__}", "n_events": n_events})
                    continue
            n_configs_obs = sum(1 for v in exp_.values() if v > 0)
            cfg = sorted(a for a, v in exp_.items() if v > 0)
            X = np.array([[1.0, *a] for a in cfg]); y = np.array([cnt.get(a, 0) for a in cfg])
            full_rank = bool(np.linalg.matrix_rank(X) == X.shape[1])
            try:
                import statsmodels.api as sm
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    rp = sm.GLM(y, X, family=sm.families.Poisson(), offset=np.log([exp_[a] for a in cfg])).fit(maxiter=200)
                plain_b, plain_se = rp.params, rp.bse
            except Exception:  # noqa: BLE001
                plain_b = plain_se = None
            for i, p in enumerate(parents):
                active_exposure = sum(v for a, v in exp_.items() if a[i] == 1)
                n_active = int(sum(cnt.get(a, 0) for a in cfg if a[i] == 1))
                rows.append({"child": c, "step": s, "parent": p, "n_parents": len(parents),
                             "n_events": n_events, "n_configs_obs": n_configs_obs,
                             "parent_active_exposure": active_exposure,
                             "true_theta": true_theta[(p, c)], "theta_hat": float(th[i]), "se": float(se[i]),
                             "true_Q": float(Q[s, s + 1]), "Q_hat": float(qh), "status": status,
                             "firth_warning": firth_warning,
                             "n_active_events": n_active, "full_rank": full_rank,
                             "plain_theta": float(plain_b[i + 1]) if plain_b is not None else np.nan,
                             "plain_se": float(plain_se[i + 1]) if plain_b is not None else np.nan})
    return pd.DataFrame(rows)


def summarize(df):
    d = df[df.status.isin(["mle", "firth_autoswitch"])].copy()
    d["err"] = d.theta_hat - d.true_theta
    d["covered"] = (d.err.abs() <= 1.96 * d.se)
    d["Q_rel_err"] = d.Q_hat / d.true_Q - 1

    def block(g):
        return {"n": int(len(g)), "bias": float(g.err.mean()), "rmse": float(np.sqrt((g.err ** 2).mean())),
                "median_abs_err": float(g.err.abs().median()), "coverage95": float(g.covered.mean()),
                "median_se": float(g.se.median())}

    out = {"all": block(d),
           "by_status": {k: block(g) for k, g in d.groupby("status")},
           "by_n_parents": {int(k): block(g) for k, g in d.groupby("n_parents")},
           "by_events": {str(k): block(g) for k, g in d.groupby(pd.cut(d.n_events, [0, 50, 200, 1000, 1e9]), observed=True)},
           "plain_glm_full_rank_by_active_events": {
               str(k): {"n": int(len(g)), "bias": float((g.plain_theta - g.true_theta).mean()),
                        "rmse": float(np.sqrt(((g.plain_theta - g.true_theta) ** 2).mean())),
                        "coverage95": float(((g.plain_theta - g.true_theta).abs() <= 1.96 * g.plain_se).mean())}
               for k, g in d[d.full_rank].groupby(pd.cut(d[d.full_rank].n_active_events, [-1, 0, 9, 29, 99, 1e9]), observed=True)},
           "share_full_rank": float(d.full_rank.mean()),
           "Q_median_abs_rel_err": float(d.drop_duplicates(["child", "step"]).Q_rel_err.abs().median()),
           "failed_fits": int((~df.status.isin(["mle", "firth_autoswitch"])).sum()),
           "firth_warnings": int(df.get("firth_warning", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--max_in", type=int, default=6)
    ap.add_argument("--max_out", type=int, default=6)
    ap.add_argument("--feedback_frac", type=float, default=0.0)
    ap.add_argument("--trigger", choices=["failed", "top2"], default="top2")
    ap.add_argument("--repair", type=float, nargs=2, default=[0.05, 0.2])
    ap.add_argument("--partial", type=float, nargs=2, default=[0.01, 0.05])
    ap.add_argument("--T_max", type=float, default=10000.0)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--output_dir", type=str, default="output/large_network")
    a = ap.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    net, Qs, edges = build(a.n, a.max_in, a.max_out, a.feedback_frac, a.seed, a.trigger, tuple(a.repair), tuple(a.partial))
    indeg = pd.Series([len(net.parents[c]) for c in Qs])
    info = {"args": vars(a), "n_components": len(Qs), "n_edges": len(edges),
            "states_hist": pd.Series([Q.shape[0] for Q in Qs.values()]).value_counts().sort_index().to_dict(),
            "in_degree_hist": indeg.value_counts().sort_index().to_dict(),
            "max_out_degree": int(pd.Series([p for p, _, _ in edges]).value_counts().max())}
    print(json.dumps(info, default=str), flush=True)

    trajs, sim_times, n_events = [], [], []
    for r in range(a.reps):
        ts = time.time()
        tr = simulate_gillespie(net, T_max=a.T_max, seed=a.seed + 1000 + r, max_events=5_000_000)
        sim_times.append(time.time() - ts)
        n_events.append(len(tr.events))
        trajs.append(tr)
        print(f"rep {r}: {len(tr.events)} events in {sim_times[-1]:.1f}s; "
              f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB", flush=True)

    te = time.time()
    df = estimate(net, Qs, edges, trajs)
    est_time = time.time() - te
    df.to_csv(out / "estimates.csv", index=False)
    summ = summarize(df)
    summ.update(info)
    summ.update({"events_per_rep": n_events, "sim_seconds_per_rep": sim_times,
                 "estimation_seconds": est_time, "total_seconds": time.time() - t0,
                 "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6})
    with open(out / "summary.json", "w") as f:
        json.dump(summ, f, indent=2, default=str)
    print(json.dumps(summ, indent=2, default=str))


if __name__ == "__main__":
    main()

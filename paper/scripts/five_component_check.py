"""
Five-component example (simulation_study.tex, Section 7.2): exact stationary
availabilities from the 16,384-state enriched joint generator vs Monte Carlo.

    python paper/scripts/five_component_check.py     # about a minute with 8 workers

Monte Carlo design as in the original paper: N = 10,000 replications, T = 1,000
days, warm-up 50 days, time-average availability over [50, 1000]; 95% CI from
the across-replication SD. Output: paper/tables/five_component.json
"""
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from ctmc_network.experiments.exact_32state import build_joint_generator, steady_state, component_avail, system_avail_series
from ctmc_network.experiments.five_component import build_five_component_network
from ctmc_network.simulation.gillespie import simulate_gillespie

N, T, WARM, SEED = 10_000, 1_000.0, 50.0, 20261026
OUT = Path(__file__).resolve().parents[1] / "tables" / "five_component.json"


def one(rep):
    net = build_five_component_network(use_dependencies=True)
    tr = simulate_gillespie(net, T_max=T, warmup=WARM, seed=SEED + rep)
    return [tr.component_availability(c) for c in net.components] + [tr.system_availability()]


def main():
    res = {}
    for dep in (False, True):
        net = build_five_component_network(use_dependencies=dep)
        Q, states = build_joint_generator(net)
        pi = steady_state(Q)
        ids = list(net.components)
        res["exact_dep" if dep else "exact_ind"] = {
            **{c: float(component_avail(pi, states, i)) for i, c in enumerate(ids)},
            "SYSTEM": float(system_avail_series(pi, states))}
    with mp.Pool(8) as pool:
        A = np.array(pool.map(one, range(N), chunksize=200))
    ids = list(build_five_component_network(True).components) + ["SYSTEM"]
    m, se = A.mean(0), A.std(0, ddof=1) / np.sqrt(N)
    res["mc_dep"] = {c: {"mean": float(m[i]), "ci95": [float(m[i] - 1.96 * se[i]), float(m[i] + 1.96 * se[i])],
                         "covers_exact": bool(abs(m[i] - res["exact_dep"][c]) <= 1.96 * se[i])}
                     for i, c in enumerate(ids)}
    res["design"] = {"N": N, "T": T, "warmup": WARM, "seed": SEED}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

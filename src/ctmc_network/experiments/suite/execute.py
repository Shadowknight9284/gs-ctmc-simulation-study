"""
Run a sweep in parallel with resume, and aggregate results.

Output directory layout:
  runs/<run_id>.json        one per finished run (spec + timings + run metrics)
  params/<run_id>.csv       one per finished run (parameter rows)
  runs.csv, params.csv      combined tables (written by aggregate())
  manifest.json             sweep config, git commit, package versions
Runs whose runs/<run_id>.json already exists are skipped.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import subprocess
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ctmc_network.experiments.suite.config import RunSpec, expand_sweep
from ctmc_network.experiments.suite.run import run_one


def run_metrics(params: pd.DataFrame) -> dict:
    """Run-level summary: accuracy on true edges, detection on nulls, identifiability."""
    m: dict = {}
    if params.empty:
        return m
    ident = params.method != "unidentified"
    tr = params[(params.kind == "true") & ident]
    m["share_identified"] = float(ident.mean())
    m["share_mle_exists"] = float(params.mle_exists.mean())
    m["share_firth"] = float((params.method == "firth").mean())
    m["median_act_events"] = float(params.loc[params.kind == "true", "act_events"].median())
    if len(tr):
        err = tr.est - tr.true_theta
        m["bias"] = float(err.mean())
        m["rmse"] = float(np.sqrt((err ** 2).mean()))
        m["coverage95"] = float((err.abs() <= 1.96 * tr.se).mean())
        m["tpr"] = float(((tr.est / tr.se).abs() > 1.96).mean())
    for kind in ("random", "hard"):
        nu = params[(params.kind == kind) & ident]
        m[f"fpr_{kind}"] = float(((nu.est / nu.se).abs() > 1.96).mean()) if len(nu) else float("nan")
        m[f"n_null_{kind}"] = int(len(nu))
    return m


def _worker(args):
    spec_dict, out = args
    spec = RunSpec(**spec_dict)
    out = Path(out)
    try:
        info, params = run_one(spec)
        info.update(run_metrics(params))
        params.to_csv(out / "params" / f"{spec.run_id}.csv", index=False)
        (out / "runs" / f"{spec.run_id}.json").write_text(json.dumps(info, default=float))
        return spec.run_id, "ok", info.get("sec_sim", 0) + info.get("sec_stats", 0) + info.get("sec_fit", 0)
    except Exception:  # noqa: BLE001
        (out / "errors").mkdir(exist_ok=True)
        (out / "errors" / f"{spec.run_id}.txt").write_text(traceback.format_exc())
        return spec.run_id, "error", 0.0


def run_sweep(sweep, out_dir, workers: int = 4) -> dict:
    out = Path(out_dir)
    for sub in ("runs", "params"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    specs = expand_sweep(sweep)
    done = {p.stem for p in (out / "runs").glob("*.json")}
    todo = [s for s in specs if s.run_id not in done]
    manifest = {"n_specs": len(specs), "already_done": len(specs) - len(todo),
                "sweep": sweep if isinstance(sweep, dict) else str(sweep),
                "git_commit": _git_commit(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    t0 = time.time()
    results = []
    if todo:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers, maxtasksperchild=1) as pool:
            for i, r in enumerate(pool.imap_unordered(_worker, [(asdict(s), str(out)) for s in todo]), 1):
                results.append(r)
                print(f"[{i}/{len(todo)}] {r[0]} {r[1]} ({r[2]:.1f}s)", flush=True)
    aggregate(out)
    return {"total": len(specs), "ran": len(todo), "errors": sum(r[1] == "error" for r in results),
            "seconds": time.time() - t0}


def aggregate(out_dir) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = Path(out_dir)
    runs = pd.DataFrame([json.loads(p.read_text()) for p in sorted((out / "runs").glob("*.json"))])
    files = sorted((out / "params").glob("*.csv"))
    params = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
    runs.to_csv(out / "runs.csv", index=False)
    params.to_csv(out / "params.csv", index=False)
    return runs, params


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=Path(__file__).resolve().parent).strip()
    except Exception:  # noqa: BLE001
        return "unknown"

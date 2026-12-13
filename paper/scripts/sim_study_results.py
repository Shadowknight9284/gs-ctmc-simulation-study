"""
Figures and tables for paper/simulation_study.tex from the simulation-suite sweeps.

    python paper/scripts/sim_study_results.py

Inputs (produced by `python -m ctmc_network.experiments.suite run <yaml> --out <dir>`):
  output/suite/sim_study_structure/{runs.csv, params.csv}   (sweeps/sim_study_structure.yaml)
  output/suite/sim_study_nulls/{runs.csv, params.csv}       (sweeps/sim_study_nulls.yaml)
Outputs:
  paper/figures/simstudy/*.pdf
  paper/tables/simstudy_*.tex
  paper/tables/simstudy_numbers.json   (every number quoted in the text)

Unit of analysis: one estimated coupling parameter (one candidate parent of one
(child, degradation step)). Within a design cell, parameters are pooled over
replications; Monte Carlo standard errors are computed across replications
(the replication is the independent unit).
  identified  : the (child, step) design [1, A_obs] has full column rank
  MLE exists  : the exact existence check passes (otherwise Firth was used)
  coverage    : |est - true| <= 1.96 * se         (true edges, identified)
  power       : |est / se| > 1.96                 (true edges, identified)
  FPR         : |est / se| > 1.96                 (null candidates, identified)
  fit_failed  : Firth fit warned of non-convergence (see load()); excluded and counted
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "output" / "suite"
FIG = ROOT / "paper" / "figures" / "simstudy"
TAB = ROOT / "paper" / "tables"
FAMILY_ORDER = ["random_dag", "chain", "hub", "layered", "sibling"]
ACT_ORDER = ["low", "medium", "high"]
COLORS = {"random_dag": "#2563eb", "chain": "#16a34a", "hub": "#ea580c", "layered": "#9333ea", "sibling": "#dc2626"}
ACT_COLORS = {"low": "#94a3b8", "medium": "#3b82f6", "high": "#1e3a8a"}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7.5, "figure.dpi": 150})


def load(name):
    d = SUITE / name
    runs = pd.read_csv(d / "runs.csv")
    params = pd.read_csv(d / "params.csv")
    keep = [c for c in runs.columns if c not in params.columns or c == "run_id"]
    params = params.merge(runs[keep], on="run_id", how="inner")  # completed runs only
    # A Firth fit "failed" if _firth_poisson raised FirthConvergenceWarning (no
    # convergence, non-finite output, or SE > 1e3), recorded by the suite as
    # `firth_warning`. The earlier post-hoc screen (non-finite SE, SE > 100,
    # |est| > 25) is kept as a second check. Failures are excluded from accuracy and
    # detection metrics and counted separately.
    warned = params["firth_warning"].astype(bool) if "firth_warning" in params else False
    params["fit_failed"] = (params.method == "firth") & (warned | ~np.isfinite(params.se) | (params.se > 100)
                                                        | (params.est.abs() > 25))
    params["ident"] = (params.method != "unidentified") & ~params.fit_failed
    params["err"] = params.est - params.true_theta
    params["z"] = params.est / params.se
    return runs, params


def per_rep(params, by, fn):
    """Apply fn to each (cell, rep) group; return the mean and MC SE across reps."""
    g = params.groupby(by + ["rep"]).apply(fn, include_groups=False).rename("v").reset_index()
    out = g.groupby(by)["v"].agg(["mean", "std", "count"]).reset_index()
    out["mcse"] = out["std"] / np.sqrt(out["count"])
    return out.drop(columns="std")


def m_identified(d):
    t = d[d.kind == "true"]
    return t.ident.mean() if len(t) else np.nan


def m_exists(d):
    t = d[(d.kind == "true") & d.ident]
    return t.mle_exists.mean() if len(t) else np.nan


def m_rmse(d, method=None):
    t = d[(d.kind == "true") & d.ident]
    if method:
        t = t[t.method == method]
    return float(np.sqrt((t.err ** 2).mean())) if len(t) else np.nan


def m_bias(d, method=None):
    t = d[(d.kind == "true") & d.ident]
    if method:
        t = t[t.method == method]
    return t.err.mean() if len(t) else np.nan


def m_cov(d, method=None):
    t = d[(d.kind == "true") & d.ident]
    if method:
        t = t[t.method == method]
    return (t.err.abs() <= 1.96 * t.se).mean() if len(t) else np.nan


def m_power(d):
    t = d[(d.kind == "true") & d.ident]
    return (t.z.abs() > 1.96).mean() if len(t) else np.nan


def m_count(kind):
    def f(d):
        return float(((d.kind == kind) & d.ident).sum())
    return f


def m_fpr(kind):
    def f(d):
        t = d[(d.kind == kind) & d.ident]
        return (t.z.abs() > 1.96).mean() if len(t) else np.nan
    return f


def _logx(ax, ticks=(500, 1000, 2000, 8000)):
    from matplotlib.ticker import FixedLocator, NullLocator
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:,}" for t in ticks])


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def fig_identifiability(params):
    """Share of true-edge parameters identified, by log length; panels = family, lines = activity."""
    s = per_rep(params, ["family", "activity", "T_max"], m_identified)
    fig, axes = plt.subplots(1, 5, figsize=(10, 2.3), sharey=True)
    for ax, fam in zip(axes, FAMILY_ORDER):
        for act in ACT_ORDER:
            r = s[(s.family == fam) & (s.activity == act)].sort_values("T_max")
            ax.errorbar(r.T_max, r["mean"], yerr=1.96 * r.mcse, marker="o", ms=3, capsize=2,
                        color=ACT_COLORS[act], label=act)
        _logx(ax, (500, 2000, 8000)); ax.set_title(fam); ax.set_xlabel("log length (days)")
        ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.3)
    axes[0].set_ylabel("share identified"); axes[0].legend(title="activity", loc="upper left")
    _save(fig, "identifiability_by_family")
    return s


def fig_size(params):
    s_id = per_rep(params, ["family", "n_components"], m_identified)
    s_rm = per_rep(params, ["family", "n_components"], m_rmse)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.6))
    for fam in FAMILY_ORDER:
        for ax, s in zip(axes, (s_id, s_rm)):
            r = s[s.family == fam].sort_values("n_components")
            ax.errorbar(r.n_components, r["mean"], yerr=1.96 * r.mcse, marker="o", ms=3, capsize=2,
                        color=COLORS[fam], label=fam)
    axes[0].set_ylabel("share identified"); axes[1].set_ylabel("RMSE (identified true edges)")
    for ax in axes:
        ax.set_xlabel("number of components"); ax.grid(alpha=0.3)
    axes[0].legend()
    _save(fig, "by_network_size")
    return s_id, s_rm


def fig_accuracy(params):
    """RMSE and coverage by log length, plain MLE vs Firth, high activity."""
    hi = params[params.activity == "high"]
    rows = []
    for meth in ("mle", "firth"):
        for name, fn in (("rmse", m_rmse), ("coverage", m_cov), ("bias", m_bias)):
            s = per_rep(hi, ["T_max"], lambda d, fn=fn, meth=meth: fn(d, meth))
            s["method"], s["metric"] = meth, name
            rows.append(s)
    s = pd.concat(rows)
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.5))
    for ax, metric in zip(axes, ("bias", "rmse", "coverage")):
        for meth, col in (("mle", "#2563eb"), ("firth", "#dc2626")):
            r = s[(s.metric == metric) & (s.method == meth)].sort_values("T_max")
            ax.errorbar(r.T_max, r["mean"], yerr=1.96 * r.mcse, marker="o", ms=3, capsize=2, color=col,
                        label={"mle": "plain MLE (exists)", "firth": "Firth (separated)"}[meth])
        _logx(ax, (500, 2000, 8000)); ax.set_xlabel("log length (days)"); ax.set_title(metric); ax.grid(alpha=0.3)
    axes[0].axhline(0, color="k", lw=0.8); axes[2].axhline(0.95, color="k", ls="--", lw=0.8)
    axes[0].legend()
    _save(fig, "accuracy_mle_vs_firth")
    return s


def fig_information(params):
    """Error and coverage by the number of child events while the parent was active."""
    t = params[(params.kind == "true") & params.ident].copy()
    bins = [-1, 0, 4, 9, 29, 99, 1e12]; labels = ["0", "1-4", "5-9", "10-29", "30-99", "100+"]
    t["info"] = pd.cut(t.act_events, bins, labels=labels)
    rows = []
    for lab, d in t.groupby("info", observed=True):
        rows.append({"events": str(lab), "n": len(d), "share_firth": float((d.method == "firth").mean()),
                     "bias": float(d.err.mean()), "rmse": float(np.sqrt((d.err ** 2).mean())),
                     "median_abs_err": float(d.err.abs().median()),
                     "coverage": float((d.err.abs() <= 1.96 * d.se).mean()),
                     "power": float((d.z.abs() > 1.96).mean())})
    tab = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    x = np.arange(len(tab))
    ax.bar(x, tab.median_abs_err, color="#93c5fd", label="median |error|")
    ax.set_xticks(x); ax.set_xticklabels(tab.events); ax.set_xlabel("child events while parent active")
    ax.set_ylabel("median |error|")
    ax2 = ax.twinx(); ax2.plot(x, tab.coverage, "o-", color="#dc2626", label="coverage")
    ax2.axhline(0.95, color="#dc2626", ls="--", lw=0.8); ax2.set_ylim(0, 1.05); ax2.set_ylabel("coverage")
    _save(fig, "error_vs_information")
    return tab


def fig_fpr(params):
    s_r = per_rep(params, ["activity", "T_max"], m_fpr("random"))
    s_h = per_rep(params, ["activity", "T_max"], m_fpr("hard"))
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.6), sharey=True)
    for ax, s, title in ((axes[0], s_r, "random nulls"), (axes[1], s_h, "hard nulls (siblings/grandparents)")):
        for act in ACT_ORDER:
            r = s[s.activity == act].sort_values("T_max")
            ax.errorbar(r.T_max, r["mean"], yerr=1.96 * r.mcse, marker="o", ms=3, capsize=2,
                        color=ACT_COLORS[act], label=act)
        ax.axhline(0.05, color="k", ls="--", lw=0.8); _logx(ax, (500, 2000, 8000)); ax.set_title(title); ax.set_ylim(0, 1)
        ax.set_xlabel("log length (days)"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("false-positive rate (|z| > 1.96)"); axes[0].legend(title="activity")
    _save(fig, "false_positives")
    return s_r, s_h


def fpr_by_method(params):
    rows = []
    for (act, T, meth, kind), d in params[params.ident & params.kind.isin(["random", "hard"])].groupby(
            ["activity", "T_max", "method", "kind"]):
        rows.append({"activity": act, "T_max": T, "method": meth, "kind": kind, "n": len(d),
                     "fpr": float((d.z.abs() > 1.96).mean())})
    return pd.DataFrame(rows)


def fig_runtime(runs):
    g = runs.groupby("n_components")
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.6))
    for T, d in runs.groupby("T_max"):
        gg = d.groupby("n_components")
        axes[0].plot(gg.events.mean().index, gg.events.mean(), "o-", ms=3, label=f"T = {T:g} d")
        per_event = (d.sec_sim / d.events.clip(lower=1)).groupby(d.n_components).median() * 1e6
        axes[1].plot(per_event.index, per_event, "o-", ms=3, label=f"T = {T:g} d")
    axes[0].set_yscale("log"); axes[0].set_ylabel("events simulated (mean)")
    axes[1].set_ylabel("simulation time per event (µs, median)")
    for ax in axes:
        ax.set_xlabel("number of components"); ax.grid(alpha=0.3)
    axes[0].legend()
    _save(fig, "runtime")
    return g


def fig_nulls(params):
    rows = []
    for kind in ("random", "hard"):
        s = per_rep(params, ["family", "null_edge_frac", "hard_null_share", "T_max"], m_fpr(kind))
        s["kind"] = kind
        rows.append(s)
    s = pd.concat(rows).dropna(subset=["mean"])
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.5), sharey=True)
    for ax, fam in zip(axes, ["random_dag", "layered", "sibling"]):
        for (kind, T), r in s[(s.family == fam)].groupby(["kind", "T_max"]):
            r = r.groupby("null_edge_frac")["mean"].mean()
            ax.plot(r.index, r.values, "o-" if kind == "hard" else "s--", ms=3,
                    color="#dc2626" if kind == "hard" else "#2563eb", alpha=1.0 if T > 2000 else 0.5,
                    label=f"{kind}, T = {T:g} d")
        ax.axhline(0.05, color="k", ls="--", lw=0.8); ax.set_title(fam); ax.set_xlabel("share of null candidates")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("false-positive rate"); axes[0].legend()
    _save(fig, "nulls_sweep")
    return s


def tex_table(df, path, caption, label, fmt):
    cols = list(df.columns)
    lines = [r"\begin{table}[H]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{@{}" + "l" * 1 + "r" * (len(cols) - 1) + "@{}}", r"\toprule",
             " & ".join(cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(fmt.get(c, str)(r[c]) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / path).write_text("\n".join(lines) + "\n")


def main():
    numbers = {}
    runs, params = load("sim_study_structure")
    numbers["structure"] = {"runs": int(len(runs)), "params": int(len(params)),
                            "true_params": int((params.kind == "true").sum()),
                            "events_total": int(runs.events.sum()),
                            "compute_minutes": float(runs[["sec_sim", "sec_stats", "sec_fit"]].sum().sum() / 60)}
    s_id = fig_identifiability(params)
    s_size_id, s_size_rm = fig_size(params)
    s_acc = fig_accuracy(params)
    info = fig_information(params)
    s_r, s_h = fig_fpr(params)
    fig_runtime(runs)

    # Table 1: share identified by family x (activity, T)
    Ts = sorted(params.T_max.unique())
    t1 = pd.DataFrame({"family": FAMILY_ORDER})
    for a in ACT_ORDER:
        for T in Ts:
            col = []
            for fam in FAMILY_ORDER:
                r = s_id[(s_id.family == fam) & (s_id.activity == a) & (s_id.T_max == T)]
                col.append(float(r["mean"].iloc[0]) if len(r) else np.nan)
            t1[f"{a[0].upper()}{int(T)}"] = col
    tex_table(t1, "simstudy_identified.tex",
              "Share of true coupling parameters that are identified (full-rank design), by graph family. "
              "Columns: parent activity (L/M/H = low/medium/high) and log length in days. "
              "Pooled over network sizes and replications.",
              "tab:simstudy_identified", {c: (lambda v: f"{v:.2f}") for c in t1.columns[1:]} | {"family": lambda v: v.replace("_", r"\_")})
    numbers["identified_by_cell"] = s_id.round(4).to_dict("records")

    # Table 2: accuracy by information
    tex_table(info.rename(columns={"events": "events", "share_firth": "Firth share", "median_abs_err": r"median $|$err$|$",
                                   "rmse": "RMSE"}),
              "simstudy_information.tex",
              "Accuracy of identified true-edge estimates by the number of child events observed while the "
              "parent was active (all designs pooled). Coverage is of Wald 95\\% intervals.",
              "tab:simstudy_information",
              {"events": str, "n": lambda v: f"{int(v):,}", "Firth share": lambda v: f"{v:.2f}",
               "bias": lambda v: f"{v:+.3f}", "RMSE": lambda v: f"{v:.3f}", r"median $|$err$|$": lambda v: f"{v:.3f}",
               "coverage": lambda v: f"{v:.3f}", "power": lambda v: f"{v:.2f}"})
    numbers["information"] = info.round(4).to_dict("records")

    # Table 3: false positives by activity x T
    fpr = s_r.merge(s_h, on=["activity", "T_max"], suffixes=("_random", "_hard"))
    fpr["activity"] = pd.Categorical(fpr.activity, ACT_ORDER); fpr = fpr.sort_values(["activity", "T_max"])
    t3 = pd.DataFrame({"activity": fpr.activity.astype(str), "log length": fpr.T_max.astype(int),
                       "FPR random": [f"{m:.3f} ({s:.3f})" for m, s in zip(fpr.mean_random, fpr.mcse_random)],
                       "FPR hard": [f"{m:.3f} ({s:.3f})" for m, s in zip(fpr.mean_hard, fpr.mcse_hard)]})
    tex_table(t3, "simstudy_fpr.tex",
              "False-positive rate ($|z|>1.96$) on null candidate parents (true $\\theta=0$), by parent activity "
              "and log length. Monte Carlo SE across replications in parentheses. Nominal level 0.05. The low-activity, "
              "500-day hard-null cell rests on only 3 identified estimates.",
              "tab:simstudy_fpr", {c: str for c in t3.columns})
    numbers["fpr"] = fpr.round(4).to_dict("records")
    numbers["accuracy_high_activity"] = s_acc.round(4).to_dict("records")
    numbers["by_size_identified"] = s_size_id.round(4).to_dict("records")
    numbers["by_size_rmse"] = s_size_rm.round(4).to_dict("records")
    numbers["runtime"] = runs.groupby("n_components").agg(events=("events", "mean"), sec_sim=("sec_sim", "mean"),
                                                         sec_fit=("sec_fit", "mean")).reset_index().round(3).to_dict("records")
    fm = fpr_by_method(params)
    numbers["fpr_by_method"] = fm.round(4).to_dict("records")
    numbers["firth_failed"] = {"true": int(params[(params.kind == "true")].fit_failed.sum()),
                               "all": int(params.fit_failed.sum()),
                               "firth_fits": int((params.method == "firth").sum())}
    numbers["share_firth_identified_true"] = float((params[(params.kind == "true") & params.ident].method == "firth").mean())

    nulls_dir = SUITE / "sim_study_nulls"
    if (nulls_dir / "runs.csv").exists():
        nruns, nparams = load("sim_study_nulls")
        s_n = fig_nulls(nparams)
        numbers["nulls"] = {"runs": int(len(nruns)), "cells": s_n.round(4).to_dict("records")}

    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "simstudy_numbers.json").write_text(json.dumps(numbers, indent=1, default=float))
    print(json.dumps({k: v for k, v in numbers.items() if k in ("structure", "share_firth_identified_true", "firth_failed")}, indent=1))
    print(fm.pivot_table(index=["activity", "T_max"], columns=["kind", "method"], values=["fpr", "n"]).round(3).to_string())
    print(info.round(3).to_string())
    print(t3.to_string())
    print(t1.round(2).to_string())


if __name__ == "__main__":
    main()

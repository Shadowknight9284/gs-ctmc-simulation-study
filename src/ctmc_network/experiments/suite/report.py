"""
Visualizer: build a self-contained HTML report (matplotlib figures embedded
as PNG) from a sweep's runs.csv / params.csv.

Sections
  1. Sweep overview (runs, factors varied, runtime)
  2. Accuracy on true edges: RMSE, bias, coverage by each varied factor
  3. Detection: true-positive rate and false-positive rate on random vs hard nulls
  4. Identifiability: share identified / MLE-exists by factor, and a heatmap
     over the two most-varied factors
  5. Error vs information (informative events per parameter)
  6. Example networks, one per graph family (true edges and null candidates)
  7. Per-run table
"""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FACTORS = ["family", "n_components", "activity", "T_max", "max_in", "null_edge_frac",
           "pathway_delta", "theta_low", "theta_high", "min_states", "max_states"]
PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _img(fig, caption):
    return f'<figure><img src="data:image/png;base64,{_png(fig)}"/><figcaption>{html.escape(caption)}</figcaption></figure>'


def _mcse(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def _by_factor(runs, factor, metrics, title, ylabel, refline=None):
    g = runs.groupby(factor)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    levels = list(g.groups)
    x = np.arange(len(levels))
    w = 0.8 / len(metrics)
    for i, m in enumerate(metrics):
        means = [g.get_group(l)[m].mean() for l in levels]
        errs = [1.96 * _mcse(g.get_group(l)[m]) for l in levels]
        ax.bar(x + i * w - 0.4 + w / 2, means, w, yerr=errs, capsize=3, label=m, color=PALETTE[i % len(PALETTE)])
    if refline is not None:
        ax.axhline(refline, color="k", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels([str(l) for l in levels], rotation=20)
    ax.set_xlabel(factor); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(fontsize=8)
    return fig


def _example_network(family, n=30):
    from ctmc_network.experiments.suite.config import RunSpec
    from ctmc_network.experiments.suite.generators import build_network, null_candidates
    import networkx as nx
    spec = RunSpec(family=family, n_components=n)
    rng = np.random.default_rng(spec.seed)
    net, theta, _ = build_network(spec, rng)
    nulls = null_candidates(net, spec, rng)
    G = nx.DiGraph(); G.add_nodes_from(net.components)
    G.add_edges_from(theta.keys())
    pos = nx.spring_layout(G, seed=1, k=0.6)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#64748b", arrowsize=7, width=0.8)
    child = max(net.components, key=lambda c: len(net.parents[c]))
    hard = [(j, child) for j, k in nulls[child] if k == "hard"]
    rand = [(j, child) for j, k in nulls[child] if k == "random"]
    nx.draw_networkx_edges(G, pos, edgelist=hard, ax=ax, edge_color="#dc2626", style="dashed", arrowsize=7)
    nx.draw_networkx_edges(G, pos, edgelist=rand, ax=ax, edge_color="#ea580c", style="dotted", arrowsize=7)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=40,
                           node_color=["#2563eb" if c == child else "#cbd5e1" for c in G.nodes])
    ax.set_title(f"{family}: true edges (gray); nulls for highlighted child (red = hard, orange = random)",
                 fontsize=7)
    ax.axis("off")
    return fig


def build_report(out_dir, title="Simulation suite report") -> Path:
    out = Path(out_dir)
    runs = pd.read_csv(out / "runs.csv")
    params = pd.read_csv(out / "params.csv")
    varied = [f for f in FACTORS if f in runs and runs[f].nunique() > 1]
    parts = [f"<h1>{html.escape(title)}</h1>",
             f"<p>{len(runs)} runs; {len(params):,} estimated parameters; factors varied: "
             f"<b>{', '.join(varied) or 'none'}</b>. Total compute "
             f"{(runs[['sec_sim','sec_stats','sec_fit']].sum().sum()/60):.1f} min. "
             f"Error bars are ±1.96 Monte Carlo SE across runs.</p>"]

    parts.append("<h2>1. Accuracy on true edges</h2>")
    for f in varied:
        parts.append(_img(_by_factor(runs, f, ["rmse", "bias"], f"RMSE and bias by {f}", "θ units"),
                          f"RMSE and bias of true-edge estimates by {f}."))
        parts.append(_img(_by_factor(runs, f, ["coverage95"], f"95% interval coverage by {f}", "coverage", 0.95),
                          f"Wald 95% coverage on true edges by {f} (dashed: nominal)."))

    parts.append("<h2>2. Detection: true and false positives</h2>")
    for f in varied:
        parts.append(_img(_by_factor(runs, f, ["tpr", "fpr_random", "fpr_hard"], f"Detection by {f}", "rate", 0.05),
                          f"True-positive rate on true edges and false-positive rates on random vs hard nulls "
                          f"(|z| > 1.96) by {f}. Dashed: 5%."))

    parts.append("<h2>3. Identifiability</h2>")
    for f in varied:
        parts.append(_img(_by_factor(runs, f, ["share_identified", "share_mle_exists"], f"Identifiability by {f}", "share"),
                          f"Share of parameters in full-rank designs, and share where the plain MLE exists, by {f}."))
    if len(varied) >= 2:
        f1, f2 = varied[0], varied[1]
        piv = runs.pivot_table(index=f1, columns=f2, values="share_identified", aggfunc="mean")
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        im = ax.imshow(piv.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns, rotation=20)
        ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
        ax.set_xlabel(f2); ax.set_ylabel(f1); fig.colorbar(im, ax=ax, label="share identified")
        parts.append(_img(fig, f"Identifiability boundary: share identified over {f1} × {f2}."))

    parts.append("<h2>4. Error vs information</h2>")
    tr = params[(params.kind == "true") & (params.method != "unidentified")].copy()
    if len(tr):
        tr["abs_err"] = (tr.est - tr.true_theta).abs()
        bins = [-1, 0, 4, 9, 29, 99, 1e9]; labels = ["0", "1–4", "5–9", "10–29", "30–99", "100+"]
        tr["info"] = pd.cut(tr.act_events, bins, labels=labels)
        g = tr.groupby("info", observed=True)
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        ax.bar(range(len(g)), g.abs_err.median(), color=PALETTE[0], label="median |error|")
        ax2 = ax.twinx()
        cov = g.apply(lambda d: (d.abs_err <= 1.96 * d.se).mean(), include_groups=False)
        ax2.plot(range(len(g)), cov.values, "o-", color=PALETTE[1], label="coverage")
        ax2.axhline(0.95, color=PALETTE[1], ls="--", lw=0.8); ax2.set_ylim(0, 1.05)
        ax.set_xticks(range(len(g))); ax.set_xticklabels([str(k) for k in g.groups])
        ax.set_xlabel("child events while the parent was active"); ax.set_ylabel("median |error|")
        ax2.set_ylabel("coverage")
        parts.append(_img(fig, "Accuracy and coverage by the information available for each parameter."))
        fig, ax = plt.subplots(figsize=(4.4, 4.0))
        sub = tr.sample(min(4000, len(tr)), random_state=0)
        ax.scatter(sub.true_theta, sub.est, s=4, alpha=0.3, color=PALETTE[0])
        lim = [min(0, sub.true_theta.min()), max(1.2, sub.true_theta.max())]
        ax.plot(lim, lim, "k--", lw=1); ax.set_ylim(-3, 4)
        ax.set_xlabel("true θ"); ax.set_ylabel("estimated θ")
        parts.append(_img(fig, "Estimated vs true θ on true edges (sample of up to 4,000)."))

    parts.append("<h2>5. Example networks</h2><div class='grid'>")
    for fam in sorted(runs["family"].unique()):
        parts.append(_img(_example_network(fam), f"Example {fam} network (30 components)."))
    parts.append("</div>")

    parts.append("<h2>6. Runs</h2>")
    cols = [c for c in ["run_id"] + varied + ["rep", "events", "n_edges", "rmse", "coverage95", "tpr",
                                              "fpr_random", "fpr_hard", "share_identified"] if c in runs]
    parts.append(runs[cols].round(3).to_html(index=False, classes="tbl"))

    css = """<style>
    body{font-family:system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#0f172a;background:#fff}
    h1{font-size:1.6rem} h2{margin-top:2rem;border-bottom:1px solid #e2e8f0;padding-bottom:4px}
    figure{display:inline-block;margin:8px;vertical-align:top;max-width:100%}
    figure img{max-width:100%} figcaption{font-size:.8rem;color:#475569;max-width:520px}
    .grid{display:flex;flex-wrap:wrap} .tbl{border-collapse:collapse;font-size:.75rem}
    .tbl td,.tbl th{border:1px solid #e2e8f0;padding:2px 6px}
    </style>"""
    path = out / "report.html"
    path.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
                    f"{css}</head><body>{''.join(parts)}</body></html>")
    return path

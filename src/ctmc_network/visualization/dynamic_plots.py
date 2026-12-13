"""
Dynamic visualization tools for the CTMC Network package.

Provides animated and interactive visual diagnostics for publication-quality
figures and exploratory analysis of coupled CTMC simulations.

Functions
---------
plot_simulation_animation
    Frame-by-frame animation of the Gillespie simulation on the network
    graph. Node colors transition along a gradient from working (blue) to
    failed (red). Dependency edges glow when a parent enters its trigger
    state, visualising cascade propagation.

plot_rate_matrix_evolution
    Heatmap showing how each component's effective failure rate changes
    over time as parent states fluctuate.

plot_rate_matrix_configurations
    Grid of 2×2 heatmaps for a component's generator matrix under every
    distinct parent-state configuration (2^|parents| panels).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.animation import FuncAnimation, PillowWriter
from pathlib import Path
from typing import Optional, List, Tuple

try:
    import networkx as nx
except ImportError:
    raise ImportError(
        "networkx is required for dynamic_plots. Install with: pip install networkx"
    )

from ctmc_network.core.network import Network
from ctmc_network.simulation.trajectory import Trajectory


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------
_WORKING_COLOR = np.array([0.129, 0.588, 0.953, 1.0])   # #2196F3 (blue)
_FAILED_COLOR  = np.array([0.957, 0.263, 0.212, 1.0])   # #F44336 (red)
_EDGE_IDLE     = "#AAAAAA"
_EDGE_ACTIVE   = "#FF9800"   # bright orange
_BG_COLOR      = "#1A1A2E"   # dark navy background
_TEXT_COLOR     = "#EAEAEA"


def _state_color(state: int, n_states: int = 2) -> np.ndarray:
    """Interpolate between working (blue) and failed (red) by state index."""
    frac = state / max(n_states - 1, 1)
    return (1 - frac) * _WORKING_COLOR + frac * _FAILED_COLOR


# ---------------------------------------------------------------------------
# 1. Animated Network Simulation
# ---------------------------------------------------------------------------

def plot_simulation_animation(
    network: Network,
    trajectory: Trajectory,
    *,
    t_start: float = 0.0,
    t_end: Optional[float] = None,
    fps: int = 15,
    n_frames: int = 300,
    save_path: Optional[Path] = None,
    figsize: Tuple[float, float] = (10, 8),
    dpi: int = 100,
    node_size: int = 2200,
    with_heatmap: bool = False,
    heatmap_cmap: str = "inferno",
) -> Optional[FuncAnimation]:
    """
    Animate the Gillespie simulation on the dependency graph.

    Each frame shows the network at a specific time.  Nodes are coloured on
    a continuous blue→red gradient corresponding to their discrete state
    (0 = working, 1 = failed).  Dependency edges glow orange when a parent
    enters its trigger state, highlighting real-time cascade propagation.
    A timeline bar at the bottom tracks the current simulation time.

    Parameters
    ----------
    network : Network
        The CTMC network (supplies graph topology and edge weights).
    trajectory : Trajectory
        A completed Gillespie trajectory.
    t_start, t_end : float
        Time window to animate.  Defaults to the full trajectory horizon.
    fps : int
        Frames per second in the output file.
    n_frames : int
        Total number of frames rendered.
    save_path : Path, optional
        If given, saves to GIF (``.gif``) or MP4 (``.mp4``) based on suffix.
        If *None*, returns the ``FuncAnimation`` object for interactive use.
    figsize : tuple
        Figure size in inches.  When ``with_heatmap=True`` the figure is
        widened automatically (``figsize`` controls the *left* panel size;
        the right panel adds ~60 % extra width).
    dpi : int
        Output resolution.
    node_size : int
        Size of network nodes.
    with_heatmap : bool
        If *True*, a live-building rate-evolution heatmap is displayed to
        the right of the network graph.  The heatmap paints from left to
        right as the animation progresses, showing how each component's
        effective failure rate Q̃[0→1] changes over time.  A vertical
        sweep line marks the current time.
    heatmap_cmap : str
        Matplotlib colourmap for the heatmap (only used when
        ``with_heatmap=True``).  Default ``"inferno"``.

    Returns
    -------
    FuncAnimation or None
        The animation object if ``save_path`` is None, else None (saved to
        disk).
    """
    if t_end is None:
        t_end = trajectory.T_max

    # Build NetworkX graph for layout
    G = nx.DiGraph()
    comp_ids = list(network.components.keys())
    for cid in comp_ids:
        G.add_node(cid)
    for (src, tgt) in network.edges:
        G.add_edge(src, tgt)
    pos = nx.spring_layout(G, seed=42, k=2.0)

    # Pre-compute time grid
    times = np.linspace(t_start, t_end, n_frames)

    def _states_at(t: float) -> dict:
        """Return the system state at time t by scanning the trajectory."""
        states = dict(trajectory.events[0].states)
        for ev in trajectory.events:
            if ev.time > t:
                break
            states = dict(ev.states)
        return states

    # ----- Pre-compute full rate & state matrices for heatmap mode -----
    if with_heatmap:
        n_comp = len(comp_ids)
        rate_data = np.full((n_comp, n_frames), np.nan)
        state_data = np.zeros((n_comp, n_frames))
        for fi, t in enumerate(times):
            st = _states_at(t)
            for ci, cid in enumerate(comp_ids):
                rate_data[ci, fi] = network.get_effective_rate(cid, 0, 1, st)
                state_data[ci, fi] = st[cid]

        # Colour normalisation (log scale over the full data)
        pos_rates = rate_data[rate_data > 0]
        if len(pos_rates) > 0:
            hm_vmin = max(pos_rates.min(), 1e-6)
            hm_vmax = pos_rates.max()
        else:
            hm_vmin, hm_vmax = 1e-6, 1.0
        hm_norm = mcolors.LogNorm(vmin=hm_vmin, vmax=hm_vmax)

    # =====================================================================
    # Set up figure layout
    # =====================================================================
    if with_heatmap:
        fig_w = figsize[0] + figsize[0] * 0.7
        fig_h = figsize[1]
        fig = plt.figure(figsize=(fig_w, fig_h), facecolor=_BG_COLOR)
        gs = fig.add_gridspec(
            2, 2, width_ratios=[1.0, 0.9], height_ratios=[3, 1],
            wspace=0.20, hspace=0.25,
        )
        ax_net   = fig.add_subplot(gs[:, 0])   # network (spans both rows)
        ax_heat  = fig.add_subplot(gs[0, 1])   # rate heatmap
        ax_state = fig.add_subplot(gs[1, 1], sharex=ax_heat)  # state raster
    else:
        fig, ax_net = plt.subplots(figsize=figsize, facecolor=_BG_COLOR)

    # ----- Network panel -----
    ax_net.set_facecolor(_BG_COLOR)
    ax_net.set_xlim(-1.6, 1.6)
    ax_net.set_ylim(-1.6, 1.6)
    ax_net.axis("off")

    # Title
    title = ax_net.set_title(
        "Network Simulation Animation",
        color=_TEXT_COLOR, fontsize=14, fontweight="bold", pad=15,
    )

    # Timeline bar
    bar_y = -1.45
    ax_net.plot(
        [-1.3, 1.3], [bar_y, bar_y], color="#555555", linewidth=3, zorder=1,
    )
    bar_marker, = ax_net.plot(
        [-1.3], [bar_y], "o", color="#00BCD4", markersize=10, zorder=5,
    )
    time_text = ax_net.text(
        0.0, bar_y - 0.12, "", ha="center", va="top",
        fontsize=10, color=_TEXT_COLOR, fontfamily="monospace",
    )

    # Legend
    working_patch = mpatches.Patch(
        color=_WORKING_COLOR, label="Working (state 0)",
    )
    failed_patch = mpatches.Patch(
        color=_FAILED_COLOR, label="Failed (state 1)",
    )
    cascade_patch = mpatches.Patch(
        color=_EDGE_ACTIVE, label="Active dependency",
    )
    ax_net.legend(
        handles=[working_patch, failed_patch, cascade_patch],
        loc="upper right", fontsize=8,
        facecolor="#2A2A4A", edgecolor="#555555", labelcolor=_TEXT_COLOR,
    )

    # Pre-draw edges (will be updated each frame)
    edge_artists = {}
    for (src, tgt) in network.edges:
        line, = ax_net.plot(
            [pos[src][0], pos[tgt][0]],
            [pos[src][1], pos[tgt][1]],
            color=_EDGE_IDLE, linewidth=2, alpha=0.6, zorder=2,
        )
        mx = 0.6 * pos[tgt][0] + 0.4 * pos[src][0]
        my = 0.6 * pos[tgt][1] + 0.4 * pos[src][1]
        dx = pos[tgt][0] - pos[src][0]
        dy = pos[tgt][1] - pos[src][1]
        arrow = ax_net.annotate(
            "", xy=(mx + 0.05 * dx, my + 0.05 * dy),
            xytext=(mx - 0.05 * dx, my - 0.05 * dy),
            arrowprops=dict(arrowstyle="->", color=_EDGE_IDLE, lw=2),
            zorder=3,
        )
        edge_artists[(src, tgt)] = (line, arrow)

    # Pre-draw nodes
    node_circles = {}
    node_labels = {}
    for cid in comp_ids:
        x, y = pos[cid]
        circle = plt.Circle(
            (x, y), 0.12, color=_WORKING_COLOR, ec="white",
            linewidth=2, zorder=10,
        )
        ax_net.add_patch(circle)
        node_circles[cid] = circle
        label = ax_net.text(
            x, y, cid, ha="center", va="center",
            fontsize=11, fontweight="bold", color="white", zorder=11,
        )
        node_labels[cid] = label

    # Edge weight labels
    for (src, tgt), theta in network.edges.items():
        mx = 0.5 * (pos[src][0] + pos[tgt][0])
        my = 0.5 * (pos[src][1] + pos[tgt][1])
        # theta is always stored 5D (Network.add_dependency broadcasts 2D
        # input); representative scalar at the source's first trigger state,
        # see network_plot.py's plot_network for the same convention.
        j_trigger = next(iter(network.components[src].trigger_states))
        theta_val = float(theta[0, j_trigger, 0, 0, 1])
        ax_net.text(
            mx + 0.06, my + 0.06,
            f"\u03b8={theta_val:+.2f}",
            fontsize=7, color="#BBBBBB", zorder=4,
        )

    # ----- Heatmap panels (initial setup) -----
    if with_heatmap:
        n_comp = len(comp_ids)

        # Start with NaN (masked) so the heatmap is dark/blank
        display_rates = np.full_like(rate_data, np.nan)
        display_states = np.full_like(state_data, np.nan)

        # Rate heatmap
        ax_heat.set_facecolor("#0D0D1A")
        hm_img = ax_heat.imshow(
            display_rates,
            aspect="auto", interpolation="nearest",
            cmap=heatmap_cmap, norm=hm_norm,
            extent=[t_start, t_end, n_comp - 0.5, -0.5],
        )
        ax_heat.set_yticks(range(n_comp))
        baseline_labels = [
            f"{cid}  (\u03bb\u2080={network.components[cid].Q[0,1]:.3f})"
            for cid in comp_ids
        ]
        ax_heat.set_yticklabels(baseline_labels, fontsize=8, color=_TEXT_COLOR)
        ax_heat.set_title(
            "Effective Failure Rate  Q\u0303[0\u21921](t)",
            fontsize=11, fontweight="bold", color=_TEXT_COLOR, pad=8,
        )
        ax_heat.tick_params(colors=_TEXT_COLOR, labelsize=8)

        # Colorbar
        cbar = fig.colorbar(hm_img, ax=ax_heat, pad=0.03, shrink=0.9)
        cbar.set_label("Rate (day\u207b\u00b9)", color=_TEXT_COLOR, fontsize=9)
        cbar.ax.yaxis.set_tick_params(color=_TEXT_COLOR)
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=_TEXT_COLOR)

        # Sweep line (vertical marker on heatmap)
        hm_sweep = ax_heat.axvline(t_start, color="#00BCD4", linewidth=1.5,
                                   linestyle="--", alpha=0.9)

        # State raster
        cmap_state = mcolors.ListedColormap(
            [_WORKING_COLOR[:3], _FAILED_COLOR[:3]],
        )
        ax_state.set_facecolor("#0D0D1A")
        st_img = ax_state.imshow(
            display_states,
            aspect="auto", interpolation="nearest",
            cmap=cmap_state, vmin=0, vmax=1,
            extent=[t_start, t_end, n_comp - 0.5, -0.5],
        )
        ax_state.set_yticks(range(n_comp))
        ax_state.set_yticklabels(comp_ids, fontsize=8, color=_TEXT_COLOR)
        ax_state.set_xlabel("Time (days)", fontsize=10, color=_TEXT_COLOR)
        ax_state.set_title(
            "Component State", fontsize=9, color=_TEXT_COLOR, pad=4,
        )
        ax_state.tick_params(colors=_TEXT_COLOR, labelsize=8)

        st_sweep = ax_state.axvline(t_start, color="#00BCD4", linewidth=1.5,
                                    linestyle="--", alpha=0.9)

    # =====================================================================
    # Update function
    # =====================================================================
    def update(frame_idx):
        t = times[frame_idx]
        states = _states_at(t)

        # Update nodes
        for cid in comp_ids:
            n_st = network.components[cid].n_states
            col = _state_color(states[cid], n_st)
            node_circles[cid].set_facecolor(col)

        # Update edges — glow orange if parent is in trigger state
        for (src, tgt), (line, arrow) in edge_artists.items():
            src_comp = network.components[src]
            if states[src] in src_comp.trigger_states:
                line.set_color(_EDGE_ACTIVE)
                line.set_linewidth(3.5)
                line.set_alpha(0.95)
                arrow.arrowprops["color"] = _EDGE_ACTIVE
                arrow.arrowprops["lw"] = 3
            else:
                line.set_color(_EDGE_IDLE)
                line.set_linewidth(2)
                line.set_alpha(0.6)
                arrow.arrowprops["color"] = _EDGE_IDLE
                arrow.arrowprops["lw"] = 2

        # Timeline bar
        frac = (t - t_start) / max(t_end - t_start, 1e-12)
        bar_x = -1.3 + frac * 2.6
        bar_marker.set_xdata([bar_x])
        time_text.set_text(f"t = {t:.1f} days")

        title.set_text(
            f"Network Simulation  |  t = {t:.1f} / {t_end:.0f} days"
        )

        # Update heatmap (progressive reveal)
        if with_heatmap:
            # Reveal all columns up to and including this frame
            display_rates[:, :frame_idx + 1] = rate_data[:, :frame_idx + 1]
            display_states[:, :frame_idx + 1] = state_data[:, :frame_idx + 1]
            hm_img.set_data(display_rates)
            st_img.set_data(display_states)

            # Move sweep line
            hm_sweep.set_xdata([t, t])
            st_sweep.set_xdata([t, t])

        return []

    anim = FuncAnimation(
        fig, update, frames=n_frames, interval=1000 / fps, blit=False,
    )

    if save_path is not None:
        save_path = Path(save_path)
        if save_path.suffix.lower() in (".gif",):
            anim.save(str(save_path), writer=PillowWriter(fps=fps), dpi=dpi)
        else:
            anim.save(str(save_path), fps=fps, dpi=dpi)
        plt.close(fig)
        return None
    else:
        plt.close(fig)
        return anim


# ---------------------------------------------------------------------------
# 2. Time-Varying Transition Rate Heatmap
# ---------------------------------------------------------------------------

def plot_rate_matrix_evolution(
    network: Network,
    trajectory: Trajectory,
    *,
    n_time_bins: int = 200,
    t_start: float = 0.0,
    t_end: Optional[float] = None,
    save_path: Optional[Path] = None,
    figsize: Tuple[float, float] = (14, 7),
    cmap: str = "inferno",
) -> None:
    """
    Heatmap of effective failure rates over time for every component.

    For each time bin, computes the instantaneous effective rate
    ``Q̃[0,1](t)`` using the parent states at that instant.  The result is
    a 2-D heatmap where:

    - **X-axis**: simulation time
    - **Y-axis**: component (one row per component's 0→1 failure rate)
    - **Colour**: rate magnitude (log scale)

    This clearly shows when and by how much each component's failure rate
    spikes due to parent failures.

    Parameters
    ----------
    network : Network
    trajectory : Trajectory
    n_time_bins : int
        Number of time bins along the x-axis.
    t_start, t_end : float
        Time window.
    save_path : Path, optional
    figsize : tuple
    cmap : str
        Matplotlib colormap name.
    """
    if t_end is None:
        t_end = trajectory.T_max

    comp_ids = trajectory.component_ids
    times = np.linspace(t_start, t_end, n_time_bins)

    # Build rate matrix: shape (n_components, n_time_bins)
    rate_matrix = np.zeros((len(comp_ids), n_time_bins))

    for ti, t in enumerate(times):
        # Determine state at time t
        states = dict(trajectory.events[0].states)
        for ev in trajectory.events:
            if ev.time > t:
                break
            states = dict(ev.states)

        for ci, cid in enumerate(comp_ids):
            # Effective failure rate: 0 → 1
            rate = network.get_effective_rate(cid, 0, 1, states)
            rate_matrix[ci, ti] = rate

    # Also compute the baseline rate for annotation
    baseline_rates = []
    for cid in comp_ids:
        baseline_rates.append(network.components[cid].Q[0, 1])

    # ---- Plot ----
    fig, (ax_heat, ax_state) = plt.subplots(
        2, 1, figsize=figsize, height_ratios=[3, 1],
        sharex=True, facecolor=_BG_COLOR,
    )
    for ax in (ax_heat, ax_state):
        ax.set_facecolor("#0D0D1A")

    # Heatmap
    # Use a log-aware normalisation to handle wide dynamic range
    vmin = max(rate_matrix[rate_matrix > 0].min(), 1e-6) if np.any(rate_matrix > 0) else 1e-6
    vmax = rate_matrix.max() if rate_matrix.max() > 0 else 1.0
    norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)

    im = ax_heat.imshow(
        rate_matrix,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        norm=norm,
        extent=[t_start, t_end, len(comp_ids) - 0.5, -0.5],
    )
    ax_heat.set_yticks(range(len(comp_ids)))
    ax_heat.set_yticklabels(
        [f"{cid}  (λ₀={bl:.3f})" for cid, bl in zip(comp_ids, baseline_rates)],
        fontsize=9, color=_TEXT_COLOR,
    )
    ax_heat.set_title(
        "Effective Failure Rate Evolution  Q̃[0→1](t)",
        fontsize=13, fontweight="bold", color=_TEXT_COLOR, pad=10,
    )
    ax_heat.tick_params(colors=_TEXT_COLOR)

    cbar = fig.colorbar(im, ax=ax_heat, pad=0.02, shrink=0.85)
    cbar.set_label("Rate (day⁻¹)", color=_TEXT_COLOR, fontsize=10)
    cbar.ax.yaxis.set_tick_params(color=_TEXT_COLOR)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=_TEXT_COLOR)

    # State indicator panel (bottom): show parent states as colour blocks
    state_matrix = np.zeros((len(comp_ids), n_time_bins))
    for ti, t in enumerate(times):
        states = dict(trajectory.events[0].states)
        for ev in trajectory.events:
            if ev.time > t:
                break
            states = dict(ev.states)
        for ci, cid in enumerate(comp_ids):
            state_matrix[ci, ti] = states[cid]

    cmap_state = mcolors.ListedColormap(
        [_WORKING_COLOR[:3], _FAILED_COLOR[:3]],
    )
    ax_state.imshow(
        state_matrix,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap_state,
        vmin=0, vmax=1,
        extent=[t_start, t_end, len(comp_ids) - 0.5, -0.5],
    )
    ax_state.set_yticks(range(len(comp_ids)))
    ax_state.set_yticklabels(comp_ids, fontsize=9, color=_TEXT_COLOR)
    ax_state.set_xlabel("Time (days)", fontsize=11, color=_TEXT_COLOR)
    ax_state.set_title(
        "Component State (blue = working, red = failed)",
        fontsize=10, color=_TEXT_COLOR, pad=5,
    )
    ax_state.tick_params(colors=_TEXT_COLOR)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
    else:
        plt.show()


# ---------------------------------------------------------------------------
# 3. Per-Component Rate Matrix Configurations
# ---------------------------------------------------------------------------

def plot_rate_matrix_configurations(
    network: Network,
    component_id: str,
    *,
    save_path: Optional[Path] = None,
    figsize_per_panel: Tuple[float, float] = (3.5, 3.0),
    cmap: str = "YlOrRd",
) -> None:
    """
    Grid of 2×2 heatmaps showing a component's effective generator matrix
    under every distinct parent-state configuration.

    For a component with *p* parents, there are 2^p configurations (each
    parent working or failed).  Each panel renders the full effective
    generator matrix ``Q̃^{(j)}`` as a labelled heatmap, with the
    configuration title indicating which parents are failed.

    Parameters
    ----------
    network : Network
    component_id : str
        ID of the component to inspect.
    save_path : Path, optional
    figsize_per_panel : tuple
        Size (w, h) of each sub-panel in inches.
    cmap : str
        Matplotlib colormap for heatmap cells.
    """
    comp = network.components[component_id]
    parent_ids = network.parents[component_id]
    n_parents = len(parent_ids)
    n_configs = 2 ** n_parents
    m = comp.n_states

    # Generate all parent configurations (binary enumeration)
    configs: List[dict] = []
    for cfg_idx in range(n_configs):
        parent_states = {}
        for pi, pid in enumerate(parent_ids):
            parent_states[pid] = (cfg_idx >> pi) & 1
        configs.append(parent_states)

    # Determine grid shape
    n_cols = min(n_configs, 4)
    n_rows = int(np.ceil(n_configs / n_cols))
    fig_w = figsize_per_panel[0] * n_cols
    fig_h = figsize_per_panel[1] * n_rows

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(fig_w, fig_h),
        facecolor=_BG_COLOR, squeeze=False,
    )

    # Compute all effective generators for colour normalisation
    all_matrices = []
    for parent_states in configs:
        # Build full system state (only parents matter; set component to 0)
        full_state = {cid: 0 for cid in network.components}
        for pid, ps in parent_states.items():
            full_state[pid] = ps

        Q_eff = np.zeros((m, m))
        for k in range(m):
            for l in range(m):
                if k == l:
                    continue
                Q_eff[k, l] = network.get_effective_rate(
                    component_id, k, l, full_state,
                )
            Q_eff[k, k] = -np.sum(Q_eff[k, :])
        all_matrices.append(Q_eff)

    # Global colour range (off-diag magnitudes)
    all_off_diag = [np.abs(M[np.eye(m) == 0]) for M in all_matrices]
    flat = np.concatenate(all_off_diag)
    vmin_abs = 0.0
    vmax_abs = flat.max() if len(flat) > 0 else 1.0

    for idx, (parent_states, Q_eff) in enumerate(zip(configs, all_matrices)):
        row, col = divmod(idx, n_cols)
        ax = axes[row][col]
        ax.set_facecolor("#0D0D1A")

        im = ax.imshow(
            np.abs(Q_eff), cmap=cmap, vmin=vmin_abs, vmax=vmax_abs,
            aspect="equal",
        )

        # Annotate cells
        for k in range(m):
            for l in range(m):
                val = Q_eff[k, l]
                txt_color = "white" if np.abs(val) > vmax_abs * 0.5 else "black"
                ax.text(
                    l, k, f"{val:+.4f}", ha="center", va="center",
                    fontsize=9, fontweight="bold", color=txt_color,
                )

        # Axis labels
        state_labels = comp.state_labels
        ax.set_xticks(range(m))
        ax.set_xticklabels(state_labels, fontsize=8, color=_TEXT_COLOR)
        ax.set_yticks(range(m))
        ax.set_yticklabels(state_labels, fontsize=8, color=_TEXT_COLOR)
        ax.tick_params(colors=_TEXT_COLOR)

        # Title: show which parents are failed
        failed_parents = [pid for pid, ps in parent_states.items() if ps == 1]
        if not failed_parents:
            cfg_title = "No parents failed"
        else:
            cfg_title = "Failed: " + ", ".join(failed_parents)
        ax.set_title(cfg_title, fontsize=9, fontweight="bold", color=_TEXT_COLOR)

    # Hide unused axes
    for idx in range(n_configs, n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row][col].axis("off")

    fig.suptitle(
        f"Effective Generator Q̃  for  {component_id}\n"
        f"(baseline Q[0,1] = {comp.Q[0,1]:.4f},  Q[1,0] = {comp.Q[1,0]:.4f})",
        fontsize=13, fontweight="bold", color=_TEXT_COLOR, y=1.02,
    )

    # Shared colourbar
    fig.subplots_adjust(right=0.88)
    cbar_ax = fig.add_axes([0.90, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("|rate| (day⁻¹)", color=_TEXT_COLOR, fontsize=10)
    cbar.ax.yaxis.set_tick_params(color=_TEXT_COLOR)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=_TEXT_COLOR)

    fig.subplots_adjust(left=0.08, bottom=0.08, top=0.90, wspace=0.35, hspace=0.45)

    if save_path:
        plt.savefig(
            save_path, dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )
        plt.close(fig)
    else:
        plt.show()

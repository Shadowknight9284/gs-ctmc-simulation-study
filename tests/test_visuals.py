"""
Tests for the dynamic visualization module.

These are smoke tests that verify:
  - Functions run without errors for typical inputs
  - Functions gracefully handle edge cases (empty trajectory, no parents)
  - Output files are created at the specified save paths
"""

import pytest
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # must be set before any pyplot import

from ctmc_network.core.component import Component
from ctmc_network.core.network import Network
from ctmc_network.simulation.gillespie import simulate_gillespie
from ctmc_network.visualization.dynamic_plots import (
    plot_simulation_animation,
    plot_rate_matrix_evolution,
    plot_rate_matrix_configurations,
)
from ctmc_network.visualization.network_plot import plot_network


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def paper_network():
    """Build the 5-component network from the paper."""
    net = Network()
    # G1: Generator, λ=0.050, μ=0.500
    net.add_component(Component("G1", np.array([[-0.050, 0.050], [0.500, -0.500]]), trigger_states={1}))
    # T1: Transformer, λ=0.100, μ=1.000
    net.add_component(Component("T1", np.array([[-0.100, 0.100], [1.000, -1.000]]), trigger_states={1}))
    # L1: Line 1, λ=0.033, μ=0.500
    net.add_component(Component("L1", np.array([[-0.033, 0.033], [0.500, -0.500]]), trigger_states={1}))
    # S1: Switch, λ=0.020, μ=1.000
    net.add_component(Component("S1", np.array([[-0.020, 0.020], [1.000, -1.000]]), trigger_states={1}))
    # L2: Line 2, λ=0.062, μ=1.000
    net.add_component(Component("L2", np.array([[-0.062, 0.062], [1.000, -1.000]]), trigger_states={1}))

    # Edges: G1→T1, G1→L1, T1→S1, S1→L2
    theta_g1_t1 = np.array([[0.0, 0.50], [-0.10, 0.0]])
    theta_g1_l1 = np.array([[0.0, 0.30], [-0.05, 0.0]])
    theta_t1_s1 = np.array([[0.0, 0.40], [-0.10, 0.0]])
    theta_s1_l2 = np.array([[0.0, 0.35], [-0.08, 0.0]])

    net.add_dependency("G1", "T1", theta_g1_t1)
    net.add_dependency("G1", "L1", theta_g1_l1)
    net.add_dependency("T1", "S1", theta_t1_s1)
    net.add_dependency("S1", "L2", theta_s1_l2)
    return net


@pytest.fixture
def paper_trajectory(paper_network):
    """Simulate a short trajectory on the paper network."""
    return simulate_gillespie(paper_network, T_max=50.0, seed=42)


@pytest.fixture
def minimal_network():
    """A minimal 2-component network for edge-case testing."""
    net = Network()
    Q1 = np.array([[-0.1, 0.1], [0.5, -0.5]])
    Q2 = np.array([[-0.05, 0.05], [0.3, -0.3]])
    net.add_component(Component("A", Q1, trigger_states={1}))
    net.add_component(Component("B", Q2, trigger_states={1}))
    net.add_dependency("A", "B", np.array([[0.0, 0.5], [0.0, 0.0]]))
    return net


@pytest.fixture
def minimal_trajectory(minimal_network):
    """Short trajectory on the minimal network."""
    return simulate_gillespie(minimal_network, T_max=20.0, seed=123)


@pytest.fixture
def isolated_component_network():
    """A single component with no parents — tests the zero-parent edge case."""
    net = Network()
    Q = np.array([[-0.1, 0.1], [0.5, -0.5]])
    net.add_component(Component("Solo", Q, trigger_states={1}))
    return net


# ---------------------------------------------------------------------------
# Tests for plot_simulation_animation
# ---------------------------------------------------------------------------

class TestPlotSimulationAnimation:
    """Tests for the animated network simulation."""

    def test_runs_without_error(self, paper_network, paper_trajectory, tmp_path):
        """Animation completes and saves a GIF."""
        out = tmp_path / "sim_anim.gif"
        plot_simulation_animation(
            paper_network, paper_trajectory,
            n_frames=10, fps=5, save_path=out,
        )
        assert out.exists()
        assert out.stat().st_size > 0

    def test_minimal_network(self, minimal_network, minimal_trajectory, tmp_path):
        """Works on a 2-component network."""
        out = tmp_path / "mini.gif"
        plot_simulation_animation(
            minimal_network, minimal_trajectory,
            n_frames=5, fps=5, save_path=out,
        )
        assert out.exists()

    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_returns_anim_object_when_no_save_path(self, paper_network, paper_trajectory):
        """Returns a FuncAnimation when no save path is given."""
        anim = plot_simulation_animation(
            paper_network, paper_trajectory,
            n_frames=5, fps=5, save_path=None,
        )
        from matplotlib.animation import FuncAnimation
        assert isinstance(anim, FuncAnimation)
        del anim  # explicit cleanup

    def test_time_window(self, paper_network, paper_trajectory, tmp_path):
        """Animate a sub-window of the trajectory."""
        out = tmp_path / "windowed.gif"
        plot_simulation_animation(
            paper_network, paper_trajectory,
            t_start=5.0, t_end=20.0,
            n_frames=5, fps=5, save_path=out,
        )
        assert out.exists()

    def test_with_heatmap(self, paper_network, paper_trajectory, tmp_path):
        """Animation with live-building rate heatmap renders and saves."""
        out = tmp_path / "heatmap_anim.gif"
        plot_simulation_animation(
            paper_network, paper_trajectory,
            n_frames=8, fps=5, save_path=out,
            with_heatmap=True,
        )
        assert out.exists()
        assert out.stat().st_size > 0

    def test_with_heatmap_minimal(self, minimal_network, minimal_trajectory, tmp_path):
        """Heatmap mode works on a 2-component network."""
        out = tmp_path / "heatmap_mini.gif"
        plot_simulation_animation(
            minimal_network, minimal_trajectory,
            n_frames=5, fps=5, save_path=out,
            with_heatmap=True,
        )
        assert out.exists()


# ---------------------------------------------------------------------------
# Tests for plot_rate_matrix_evolution
# ---------------------------------------------------------------------------

class TestPlotRateMatrixEvolution:
    """Tests for the time-varying rate heatmap."""

    def test_runs_without_error(self, paper_network, paper_trajectory, tmp_path):
        """Heatmap renders and saves to PNG."""
        out = tmp_path / "rate_evolution.png"
        plot_rate_matrix_evolution(
            paper_network, paper_trajectory,
            n_time_bins=50, save_path=out,
        )
        assert out.exists()
        assert out.stat().st_size > 0

    def test_minimal_network(self, minimal_network, minimal_trajectory, tmp_path):
        """Works on a 2-component network."""
        out = tmp_path / "rate_evo_mini.png"
        plot_rate_matrix_evolution(
            minimal_network, minimal_trajectory,
            n_time_bins=20, save_path=out,
        )
        assert out.exists()

    def test_time_window(self, paper_network, paper_trajectory, tmp_path):
        """Renders a sub-window."""
        out = tmp_path / "rate_evo_window.png"
        plot_rate_matrix_evolution(
            paper_network, paper_trajectory,
            t_start=10.0, t_end=40.0,
            n_time_bins=30, save_path=out,
        )
        assert out.exists()


# ---------------------------------------------------------------------------
# Tests for plot_rate_matrix_configurations
# ---------------------------------------------------------------------------

class TestPlotRateMatrixConfigurations:
    """Tests for the per-component rate matrix grid."""

    def test_component_with_one_parent(self, paper_network, tmp_path):
        """T1 has one parent (G1) → 2 panels."""
        out = tmp_path / "T1_configs.png"
        plot_rate_matrix_configurations(
            paper_network, "T1", save_path=out,
        )
        assert out.exists()
        assert out.stat().st_size > 0

    def test_component_with_no_parents(self, paper_network, tmp_path):
        """G1 has no parents → 1 panel (baseline only)."""
        out = tmp_path / "G1_configs.png"
        plot_rate_matrix_configurations(
            paper_network, "G1", save_path=out,
        )
        assert out.exists()

    def test_isolated_component(self, isolated_component_network, tmp_path):
        """Solo component with no parents."""
        out = tmp_path / "Solo_configs.png"
        plot_rate_matrix_configurations(
            isolated_component_network, "Solo", save_path=out,
        )
        assert out.exists()

    def test_all_components_in_paper_network(self, paper_network, tmp_path):
        """All 5 components produce output without errors."""
        for cid in paper_network.components:
            out = tmp_path / f"{cid}_configs.png"
            plot_rate_matrix_configurations(
                paper_network, cid, save_path=out,
            )
            assert out.exists(), f"Missing output for {cid}"


class TestPlotNetwork:
    """Tests for the static dependency-graph figure (Figure 1).

    Regression coverage for a bug where edge labels indexed
    `network.edges[...]` as if it were still a 2D matrix; since
    Network.add_dependency always broadcasts to a 5D tensor internally
    (see CLAUDE.md), `theta[0, 1]` returned an ndarray slice rather than
    a scalar, and the f-string format spec crashed with
    `TypeError: unsupported format string passed to numpy.ndarray.__format__`.
    This was only caught by running the paper's actual experiment runner
    end-to-end, not by any existing test - plot_network() itself had no
    test coverage at all before this.
    """

    def test_runs_without_error(self, paper_network, tmp_path):
        out = tmp_path / "network.png"
        plot_network(paper_network, save_path=out)
        assert out.exists()
        assert out.stat().st_size > 0

    def test_minimal_network(self, minimal_network, tmp_path):
        out = tmp_path / "minimal_network.png"
        plot_network(minimal_network, save_path=out)
        assert out.exists()

    def test_isolated_component(self, isolated_component_network, tmp_path):
        """No edges at all - must not crash on an empty edge dict."""
        out = tmp_path / "isolated.png"
        plot_network(isolated_component_network, save_path=out)
        assert out.exists()

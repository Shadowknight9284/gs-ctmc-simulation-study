"""
Regression tests for input-validation / error-handling fixes.

Each test corresponds to a specific bug found during the PyPI packaging
readiness audit (see CLAUDE.md and the plan file referenced there).
"""
import numpy as np
import pytest

from ctmc_network.core.component import Component
from ctmc_network.core.network import Network
from ctmc_network.core.validators import validate_generator
from ctmc_network.simulation.gillespie import simulate_gillespie


def test_duplicate_add_dependency_raises(two_component_network):
    """Calling add_dependency twice on the same (source, target) pair used
    to silently double the effective rate instead of raising."""
    theta = np.array([[0.0, 0.4], [-0.2, 0.0]])
    with pytest.raises(ValueError, match="already exists"):
        two_component_network.add_dependency('G1', 'T1', theta)


def test_self_dependency_raises():
    net = Network()
    Q = np.array([[-0.1, 0.1], [0.5, -0.5]])
    net.add_component(Component('A', Q, trigger_states={1}))
    theta = np.array([[0.0, 0.4], [-0.2, 0.0]])
    with pytest.raises(ValueError, match="Self-dependencies"):
        net.add_dependency('A', 'A', theta)


def test_add_component_with_non_component_raises_type_error():
    net = Network()
    with pytest.raises(TypeError):
        net.add_component("not a component")


def test_trigger_states_out_of_range_raises():
    Q = np.array([[-0.1, 0.1], [0.5, -0.5]])
    with pytest.raises(ValueError, match="trigger_states"):
        Component('C1', Q, trigger_states={5})


def test_validate_generator_rejects_ragged_list_cleanly():
    with pytest.raises(ValueError):
        validate_generator([[1.0, 2.0], [3.0]])


def test_validate_generator_rejects_plain_list_cleanly():
    # A well-formed but invalid (non-generator) plain list should raise
    # ValueError, not AttributeError, even though it's not an ndarray yet.
    with pytest.raises(ValueError):
        validate_generator([[1.0, 1.0], [1.0, 1.0]])


def test_simulate_gillespie_warmup_ge_tmax_raises_value_error(two_component_network):
    with pytest.raises(ValueError, match="warmup"):
        simulate_gillespie(two_component_network, T_max=10.0, warmup=10.0, seed=1)

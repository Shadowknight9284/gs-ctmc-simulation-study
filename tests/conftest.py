"""Shared fixtures for all tests."""
import pytest
import numpy as np
from ctmc_network.core.component import Component
from ctmc_network.core.network import Network


@pytest.fixture
def simple_2state_component():
    Q = np.array([[-0.1, 0.1], [0.5, -0.5]])
    return Component('C1', Q, trigger_states={1})


@pytest.fixture
def two_component_network():
    net = Network()
    Q1 = np.array([[-0.05, 0.05], [0.5, -0.5]])
    Q2 = np.array([[-0.02, 0.02], [0.3, -0.3]])
    net.add_component(Component('G1', Q1, trigger_states={1}))
    net.add_component(Component('T1', Q2, trigger_states={1}))
    theta = np.array([[0.0, 0.4], [-0.2, 0.0]])
    net.add_dependency('G1', 'T1', theta)
    return net

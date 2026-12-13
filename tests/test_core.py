"""Tests for Component and Network classes."""
import pytest
import numpy as np
from ctmc_network.core.component import Component
from ctmc_network.core.network import Network
from ctmc_network.core.validators import validate_generator


def test_valid_generator_passes():
    Q = np.array([[-0.1, 0.1], [0.5, -0.5]])
    validate_generator(Q)  # Should not raise


def test_invalid_negative_offdiag_raises():
    Q = np.array([[-0.1, -0.1], [0.5, -0.5]])  # Bad: Q[0,1] < 0
    with pytest.raises(ValueError, match="Off-diagonal"):
        validate_generator(Q)


def test_invalid_row_sum_raises():
    Q = np.array([[-0.1, 0.2], [0.5, -0.5]])  # Row 0 sums to 0.1
    with pytest.raises(ValueError, match="Row sums"):
        validate_generator(Q)


def test_effective_rate_no_dependency(two_component_network):
    net = two_component_network
    states = {'G1': 0, 'T1': 0}  # G1 working (not trigger)
    rate = net.get_effective_rate('T1', 0, 1, states)
    # Should equal baseline Q[0,1] since G1 is not in trigger state
    assert abs(rate - 0.02) < 1e-10


def test_effective_rate_with_dependency(two_component_network):
    net = two_component_network
    states = {'G1': 1, 'T1': 0}  # G1 FAILED (trigger state)
    rate = net.get_effective_rate('T1', 0, 1, states)
    # Should equal 0.02 * exp(0.4) > 0.02
    expected = 0.02 * np.exp(0.4)
    assert abs(rate - expected) < 1e-10


def test_neutral_element_theta_zero(two_component_network):
    """theta=0 must produce exactly the baseline rate."""
    net = two_component_network
    theta_zero = np.zeros((2, 2))
    net.edges[('G1', 'T1')] = theta_zero
    states = {'G1': 1, 'T1': 0}
    rate = net.get_effective_rate('T1', 0, 1, states)
    assert abs(rate - 0.02) < 1e-10


def test_network_serialization(two_component_network):
    """to_dict / from_dict round-trip."""
    net = two_component_network
    d = net.to_dict()
    net2 = Network.from_dict(d)
    for (src, tgt), theta in net.edges.items():
        assert np.allclose(theta, net2.edges[(src, tgt)])


def test_single_state_generator_rejected():
    """A 1x1 Q is not a valid CTMC generator (nothing to transition to)."""
    Q = np.array([[0.0]])
    with pytest.raises(ValueError, match="at least 2"):
        Component('C1', Q, trigger_states=set())


def test_disconnected_component_has_no_parents_or_children():
    """A component with no dependency edges must behave like an
    independent CTMC: empty parents/children, effective rate == baseline."""
    net = Network()
    Q_a = np.array([[-0.1, 0.1], [0.5, -0.5]])
    Q_b = np.array([[-0.2, 0.2], [0.4, -0.4]])
    net.add_component(Component('A', Q_a, trigger_states={1}))
    net.add_component(Component('B', Q_b, trigger_states={1}))
    # No add_dependency call at all - A and B are disconnected.

    assert net.parents['A'] == []
    assert net.parents['B'] == []
    assert net.children['A'] == []
    assert net.children['B'] == []

    states = {'A': 0, 'B': 0}
    rate_a = net.get_effective_rate('A', 0, 1, states)
    rate_b = net.get_effective_rate('B', 0, 1, states)
    assert abs(rate_a - Q_a[0, 1]) < 1e-12
    assert abs(rate_b - Q_b[0, 1]) < 1e-12

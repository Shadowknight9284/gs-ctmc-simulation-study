"""
Locks in the top-level public API contract: an external user should be
able to import the "build a network and simulate it" surface directly
from ctmc_network, without knowing internal submodule paths.
"""
from ctmc_network import (
    Component,
    Network,
    simulate_gillespie,
    Trajectory,
    Event,
    run_batch,
    validate_generator,
    steady_state_availability_2state,
    __version__,
)


def test_version_is_a_nonempty_string():
    assert isinstance(__version__, str) and __version__


def test_all_top_level_exports_are_callable_or_class():
    for obj in (Component, Network, simulate_gillespie, Trajectory, Event,
                run_batch, validate_generator, steady_state_availability_2state):
        assert callable(obj)


def test_can_build_and_simulate_via_top_level_api():
    import numpy as np

    Q = np.array([[-0.1, 0.1], [0.5, -0.5]])
    comp = Component("C1", Q, trigger_states={1})
    net = Network()
    net.add_component(comp)

    traj = simulate_gillespie(net, T_max=100.0, seed=0)
    assert isinstance(traj, Trajectory)
    assert 0.0 <= traj.component_availability("C1") <= 1.0


def test_estimation_and_validation_subpackages_importable():
    from ctmc_network.estimation import estimate_Q_mle, estimate_theta_map
    from ctmc_network.validation import proportional_hazards_test

    assert callable(estimate_Q_mle)
    assert callable(estimate_theta_map)
    assert callable(proportional_hazards_test)

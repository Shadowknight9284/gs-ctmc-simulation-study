"""Tests for non-homogeneous GS-CTMC simulation (Component.Q_schedule)."""
import numpy as np
import pytest

from ctmc_network.core.component import Component
from ctmc_network.core.network import Network
from ctmc_network.core.validators import steady_state_availability_2state
from ctmc_network.simulation.gillespie import simulate_gillespie


def _windowed_availability(trajectory, cid, t_start, t_end, working_states=None):
    """Time-average availability over an arbitrary [t_start, t_end)
    sub-window of a trajectory - mirrors Trajectory.component_availability's
    logic, but for a window other than [warmup, T_max]."""
    if working_states is None:
        working_states = {0}

    state = trajectory.events[0].states[cid]
    for ev in trajectory.events:
        if ev.time > t_start:
            break
        if ev.component == cid:
            state = ev.to_state

    time_working = 0.0
    prev_t = t_start
    prev_state = state
    for ev in trajectory.events:
        if ev.time <= t_start:
            continue
        if ev.time > t_end:
            break
        if ev.component == cid:
            if prev_state in working_states:
                time_working += ev.time - prev_t
            prev_t = ev.time
            prev_state = ev.to_state
    if prev_state in working_states:
        time_working += t_end - prev_t

    return time_working / (t_end - t_start)


def test_component_active_q_switches_at_schedule_boundary():
    Q1 = np.array([[-0.1, 0.1], [1.0, -1.0]])
    Q2 = np.array([[-0.5, 0.5], [1.0, -1.0]])
    comp = Component('C1', Q1, trigger_states={1}, Q_schedule=[(100.0, Q2)])
    assert np.array_equal(comp.active_Q(0.0), Q1)
    assert np.array_equal(comp.active_Q(99.9), Q1)
    assert np.array_equal(comp.active_Q(100.0), Q2)
    assert np.array_equal(comp.active_Q(1e6), Q2)


def test_q_schedule_validation_rejects_bad_entries():
    Q1 = np.array([[-0.1, 0.1], [1.0, -1.0]])
    bad_shape = np.array([[-0.1, 0.1, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="shape"):
        Component('C1', Q1, trigger_states={1}, Q_schedule=[(10.0, bad_shape)])

    not_a_generator = np.array([[-0.1, -0.1], [1.0, -1.0]])  # negative off-diagonal
    with pytest.raises(ValueError):
        Component('C1', Q1, trigger_states={1}, Q_schedule=[(10.0, not_a_generator)])

    with pytest.raises(ValueError, match="strictly increasing"):
        Component('C1', Q1, trigger_states={1},
                   Q_schedule=[(10.0, Q1), (5.0, Q1)])  # not increasing

    with pytest.raises(ValueError, match="strictly increasing"):
        Component('C1', Q1, trigger_states={1}, Q_schedule=[(0.0, Q1)])  # not > 0


def test_network_to_dict_from_dict_round_trips_q_schedule():
    Q1 = np.array([[-0.1, 0.1], [1.0, -1.0]])
    Q2 = np.array([[-0.5, 0.5], [1.0, -1.0]])
    net = Network()
    net.add_component(Component('C1', Q1, trigger_states={1}, Q_schedule=[(50.0, Q2)]))

    net2 = Network.from_dict(net.to_dict())
    comp2 = net2.components['C1']
    assert comp2.Q_schedule is not None
    assert comp2.Q_schedule[0][0] == 50.0
    assert np.array_equal(comp2.Q_schedule[0][1], Q2)
    assert np.array_equal(comp2.active_Q(100.0), Q2)


def test_simulation_unaffected_when_no_schedule_present():
    """A component with Q_schedule=None must behave identically to the
    pre-Phase-E code path (schedule_boundaries is empty, the new
    boundary-check block never triggers)."""
    Q = np.array([[-0.1, 0.1], [1.0, -1.0]])
    net = Network()
    net.add_component(Component('C1', Q, trigger_states={1}))
    traj = simulate_gillespie(net, T_max=5000.0, seed=3)
    sim_avail = traj.component_availability('C1')
    analytical = steady_state_availability_2state(Q)
    assert abs(sim_avail - analytical) < 0.02


def test_non_homogeneous_availability_matches_each_regimes_steady_state():
    """
    A single component with a scheduled Q change at t=2000: Q1 (high
    availability) for [0, 2000), Q2 (much lower availability) for
    [2000, T_max]. Averaged over many replications, the time-average
    availability within each regime's post-settling window must match
    that regime's own closed-form analytical steady-state - direct
    verification of paper Section 8.4's "Non-homogeneous GS-CTMC"
    extension.
    """
    Q1 = np.array([[-0.05, 0.05], [1.0, -1.0]])   # high availability regime
    Q2 = np.array([[-0.5, 0.5], [1.0, -1.0]])      # low availability regime (10x failure rate)
    t_switch = 2000.0
    T_max = 4000.0

    analytical_1 = steady_state_availability_2state(Q1)
    analytical_2 = steady_state_availability_2state(Q2)
    assert analytical_1 > analytical_2  # sanity: regimes are genuinely different

    n_reps = 40
    avail_1_samples = []
    avail_2_samples = []
    for seed in range(n_reps):
        net = Network()
        net.add_component(Component('C1', Q1, trigger_states={1}, Q_schedule=[(t_switch, Q2)]))
        traj = simulate_gillespie(net, T_max=T_max, seed=seed)
        # Regime 1 window: after settling from t=0, before the switch.
        avail_1_samples.append(_windowed_availability(traj, 'C1', 200.0, t_switch))
        # Regime 2 window: after settling from the switch, before T_max.
        avail_2_samples.append(_windowed_availability(traj, 'C1', t_switch + 200.0, T_max))

    sim_avail_1 = np.mean(avail_1_samples)
    sim_avail_2 = np.mean(avail_2_samples)

    assert abs(sim_avail_1 - analytical_1) < 0.02, (
        f"Regime 1: simulated {sim_avail_1:.4f} vs analytical {analytical_1:.4f}"
    )
    assert abs(sim_avail_2 - analytical_2) < 0.02, (
        f"Regime 2: simulated {sim_avail_2:.4f} vs analytical {analytical_2:.4f}"
    )


def test_scheduled_component_combined_with_dependency_edge_is_deterministic():
    """
    Combines Q_schedule with a dependency edge (B depends on A, and B
    itself has a Q_schedule) - checks the regime-change handling and
    Phase A's dirty-cache-on-firing handling don't interfere with each
    other. Same seed must give identical trajectories (the simulator is
    still exact/deterministic given a seed), and availability must be a
    well-formed probability, not NaN or out of [0, 1].
    """
    Q_a = np.array([[-0.1, 0.1], [1.0, -1.0]])
    Q_b1 = np.array([[-0.05, 0.05], [1.0, -1.0]])
    Q_b2 = np.array([[-0.3, 0.3], [1.0, -1.0]])

    def build():
        net = Network()
        net.add_component(Component('A', Q_a, trigger_states={1}))
        net.add_component(Component('B', Q_b1, trigger_states={1}, Q_schedule=[(500.0, Q_b2)]))
        net.add_dependency('A', 'B', np.array([[0.0, 0.6], [0.0, 0.0]]))
        return net

    traj1 = simulate_gillespie(build(), T_max=3000.0, seed=11)
    traj2 = simulate_gillespie(build(), T_max=3000.0, seed=11)

    assert len(traj1.events) == len(traj2.events)
    for e1, e2 in zip(traj1.events, traj2.events):
        assert e1.time == e2.time
        assert e1.component == e2.component
        assert e1.states == e2.states

    for cid in ('A', 'B'):
        avail = traj1.component_availability(cid)
        assert 0.0 <= avail <= 1.0

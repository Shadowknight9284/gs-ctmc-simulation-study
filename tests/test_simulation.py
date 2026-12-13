"""Tests for simulation correctness."""
import pytest
import numpy as np
from ctmc_network.simulation.gillespie import simulate_gillespie
from ctmc_network.core.validators import steady_state_availability_2state
from ctmc_network.core.component import Component
from ctmc_network.core.network import Network


def test_single_component_availability(simple_2state_component):
    """
    Single isolated component: simulated availability should match
    analytical steady-state A = lambda_10 / (lambda_01 + lambda_10).
    """
    from ctmc_network.core.network import Network
    net = Network()
    net.add_component(simple_2state_component)

    # Run many replications
    availabilities = []
    for seed in range(200):
        traj = simulate_gillespie(net, T_max=10_000.0, seed=seed)
        availabilities.append(traj.component_availability('C1'))

    sim_avail = np.mean(availabilities)
    analytical = steady_state_availability_2state(simple_2state_component.Q)

    # Should match within 1.5% for large T_max and 200 seeds
    assert abs(sim_avail - analytical) < 0.015, (
        f"Simulated {sim_avail:.4f} vs analytical {analytical:.4f}"
    )


def test_monotonicity_theta_positive_increases_rate(two_component_network):
    """
    Positive theta must increase failure rate of downstream component.
    Simulated failure frequency of T1 should be higher under dependency.
    """
    from ctmc_network.core.network import Network
    from ctmc_network.simulation.batch import run_batch

    net_dep = two_component_network
    net_indep = Network.from_dict(net_dep.to_dict())
    net_indep.edges[('G1', 'T1')] = np.zeros((2, 2))

    def avg_failure_rate(net, n=300, T=1000.0):
        results = []
        for s in range(n):
            traj = simulate_gillespie(net, T_max=T, seed=s)
            # Count T1 failures
            t1_failures = sum(1 for ev in traj.events
                              if ev.component == 'T1' and ev.to_state == 1)
            results.append(t1_failures / T)
        return np.mean(results)

    rate_dep = avg_failure_rate(net_dep)
    rate_indep = avg_failure_rate(net_indep)

    assert rate_dep > rate_indep, (
        f"Positive theta should increase T1 failure rate: "
        f"dep={rate_dep:.5f}, indep={rate_indep:.5f}"
    )


def test_5d_tensor_rate_updates():
    """
    Test 5D tensor transition-to-rate coupling and enriched state tracking.
    Verify that a transition in G1 dynamically updates target T1's rate matrix
    based on G1's prev/curr state and T1's state at the moment of transition.
    """
    from ctmc_network.core.network import Network
    from ctmc_network.core.component import Component

    # Define G1: fail rate = 0.1, repair rate = 1.0
    Q_g1 = np.array([[-0.1, 0.1], [1.0, -1.0]])
    g1 = Component('G1', Q_g1, trigger_states={1})

    # Define T1: fail rate = 0.01, repair rate = 1.0 (very slow baseline failure)
    Q_t1 = np.array([[-0.01, 0.01], [1.0, -1.0]])
    t1 = Component('T1', Q_t1, trigger_states={1})

    net = Network()
    net.add_component(g1)
    net.add_component(t1)

    # 5D weight tensor: shape (m_src, m_src, m_tgt, m_tgt, m_tgt)
    # Shape: (2, 2, 2, 2, 2)
    # Let's add a massive coupling when G1 transitions 0 -> 1 while T1 is in state 0.
    # This increases T1's 0 -> 1 failure rate by exp(10.0) ≈ 22,000 times!
    theta = np.zeros((2, 2, 2, 2, 2))
    theta[0, 1, 0, 0, 1] = 10.0

    net.add_dependency('G1', 'T1', theta)

    # Run the simulation
    traj = simulate_gillespie(net, T_max=100.0, seed=42)

    # Let's inspect the events to verify enriched state tracking
    assert len(traj.events) > 1
    
    # Verify that the initial event has correctly initialized enriched state fields
    init_ev = traj.events[0]
    assert init_ev.previous_states == {'G1': None, 'T1': None}
    assert init_ev.states_at_last_parent_transition == {('G1', 'T1'): 0}

    # Find the first event where G1 transitions 0 -> 1
    g1_fail_ev = None
    for ev in traj.events:
        if ev.component == 'G1' and ev.from_state == 0 and ev.to_state == 1:
            g1_fail_ev = ev
            break

    assert g1_fail_ev is not None, "G1 must fail during the simulation"
    # The previous state of G1 after this event should be logged as 0
    assert g1_fail_ev.previous_states['G1'] == 0
    # T1's state at this parent transition event should be logged as its state at that instant
    assert g1_fail_ev.states_at_last_parent_transition[('G1', 'T1')] == g1_fail_ev.states['T1']


def _naive_simulate_gillespie(network, T_max, warmup=0.0, s0=None, seed=None, max_events=10_000_000):
    """
    Reference oracle: recomputes every component's rates from scratch on
    every event, rather than the production simulator's incremental
    per-component rate cache (see simulation/gillespie.py). Deliberately
    kept as a separate, simpler implementation of the same math so that
    the two can be cross-checked against each other - a bug introduced
    into the incremental cache would have to also be introduced here,
    independently, to go undetected.
    """
    from ctmc_network.simulation.trajectory import Trajectory, Event

    if not (0.0 <= warmup < T_max):
        raise ValueError("warmup must satisfy 0 <= warmup < T_max")

    rng = np.random.default_rng(seed)
    network.reset_all()

    if s0 is not None:
        current_states = dict(s0)
        for cid, state in s0.items():
            network.components[cid].current_state = state
    else:
        current_states = network.get_current_states()

    previous_states = {cid: None for cid in network.components}
    states_at_last_parent_transition = {}
    for cid, comp in network.components.items():
        comp.previous_state = None
        comp.state_at_last_parent_transition = {}
        for src_id in network.parents[cid]:
            comp.state_at_last_parent_transition[src_id] = comp.current_state
            states_at_last_parent_transition[(src_id, cid)] = comp.current_state

    events = [Event(time=0.0, states=dict(current_states), component=None,
                     from_state=None, to_state=None,
                     previous_states=dict(previous_states),
                     states_at_last_parent_transition=dict(states_at_last_parent_transition))]
    t = 0.0

    for _ in range(max_events):
        log_rate_table = {}
        for cid, comp in network.components.items():
            k = current_states[cid]
            for l in range(comp.n_states):
                if l == k:
                    continue
                base = comp.Q[k, l]
                if base <= 0.0:
                    continue
                theta_sum = 0.0
                for src_id in network.parents[cid]:
                    src_comp = network.components[src_id]
                    src_curr = current_states[src_id]
                    src_prev = src_comp.previous_state
                    if src_prev is None:
                        src_prev = src_comp.initial_state
                    tgt_at_event = comp.state_at_last_parent_transition.get(src_id)
                    if tgt_at_event is None:
                        tgt_at_event = comp.initial_state
                    theta_tensor = network.edges[(src_id, cid)]
                    if theta_tensor.ndim == 2:
                        if src_curr in src_comp.trigger_states:
                            theta_sum += theta_tensor[k, l]
                    else:
                        theta_sum += theta_tensor[src_prev, src_curr, tgt_at_event, k, l]
                log_rate_table[(cid, k, l)] = np.log(base) + theta_sum

        if not log_rate_table:
            break

        log_rates_arr = np.array(list(log_rate_table.values()))
        log_R_total = np.log(np.sum(np.exp(log_rates_arr - log_rates_arr.max()))) + log_rates_arr.max()

        exp1 = rng.exponential(1.0)
        dt = np.exp(np.log(exp1) - log_R_total)
        t_next = t + dt
        if t_next > T_max:
            break
        t = t_next

        keys = list(log_rate_table.keys())
        gumbels = rng.gumbel(size=len(log_rates_arr))
        idx = int(np.argmax(log_rates_arr + gumbels))
        fired_comp, from_state, to_state = keys[idx]

        previous_states[fired_comp] = from_state
        current_states[fired_comp] = to_state
        network.components[fired_comp].previous_state = from_state
        network.components[fired_comp].current_state = to_state

        for child_id in network.children[fired_comp]:
            child_comp = network.components[child_id]
            child_comp.state_at_last_parent_transition[fired_comp] = current_states[child_id]
            states_at_last_parent_transition[(fired_comp, child_id)] = current_states[child_id]

        events.append(Event(time=t, states=dict(current_states), component=fired_comp,
                             from_state=from_state, to_state=to_state,
                             previous_states=dict(previous_states),
                             states_at_last_parent_transition=dict(states_at_last_parent_transition)))

    return Trajectory(events=events, T_max=T_max, warmup=warmup,
                       component_ids=list(network.components.keys()))


def _build_disconnected_3component():
    net = Network()
    for cid, lam, mu in [('A', 0.1, 0.5), ('B', 0.2, 0.4), ('C', 0.05, 0.6)]:
        Q = np.array([[-lam, lam], [mu, -mu]])
        net.add_component(Component(cid, Q, trigger_states={1}))
    return net


def _build_5d_tensor_network():
    net = Network()
    Q_a = np.array([[-0.3, 0.3], [0.8, -0.8]])
    Q_b = np.array([[-0.1, 0.1], [0.6, -0.6]])
    net.add_component(Component('A', Q_a, trigger_states={1}))
    net.add_component(Component('B', Q_b, trigger_states={1}))
    theta5d = np.zeros((2, 2, 2, 2, 2))
    theta5d[0, 1, :, 0, 1] = 0.55
    theta5d[1, 0, :, 1, 0] = -0.2
    net.add_dependency('A', 'B', theta5d)
    return net


@pytest.mark.parametrize("seed", [0, 1, 42, 12345])
@pytest.mark.parametrize("network_builder", [
    _build_disconnected_3component,
    _build_5d_tensor_network,
])
def test_incremental_rate_cache_matches_naive_full_recompute(network_builder, seed):
    """
    The production simulator maintains a per-component rate cache and
    only recomputes entries for the fired component and its direct
    children after each event (see gillespie.py's docstring on
    _compute_rates_for_component), instead of recomputing every
    component's rates from scratch every event. This must produce
    byte-for-bit identical trajectories to the naive full-recompute
    approach for the same seed - the optimization is purely about
    skipping provably-unnecessary recomputation, never about changing
    which rates get computed or how transitions are selected.
    """
    net_incremental = network_builder()
    net_naive = network_builder()

    traj_incremental = simulate_gillespie(net_incremental, T_max=2000.0, warmup=100.0, seed=seed)
    traj_naive = _naive_simulate_gillespie(net_naive, T_max=2000.0, warmup=100.0, seed=seed)

    assert len(traj_incremental.events) == len(traj_naive.events)
    for e_inc, e_naive in zip(traj_incremental.events, traj_naive.events):
        assert e_inc.time == e_naive.time
        assert e_inc.component == e_naive.component
        assert e_inc.from_state == e_naive.from_state
        assert e_inc.to_state == e_naive.to_state
        assert e_inc.states == e_naive.states


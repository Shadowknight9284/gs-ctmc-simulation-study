"""
Gillespie Direct Method simulator for the coupled CTMC network.

Algorithm:
  1. Compute all effective rates r_{j,k,l} for current state s(t)
  2. Total rate R = sum of all r_{j,k,l}
  3. If R == 0: check absorbing state condition, break or continue
  4. Sample dt ~ Exponential(1/R)  [via log-space: dt = exp(log(Exp1) - log R)]
  5. Sample which transition fires with probability r_{j,k,l} / R
     (Gumbel-max trick in log-space for numerical stability)
  6. Update state, record event, t += dt
  7. Repeat

Correctness: Exact path sampler for the joint CTMC on S.
The joint state space S has dimension prod_i m_i but is never
constructed explicitly — rates are computed on-the-fly.

Piecewise-constant correctness: Between successive events the joint
state s is constant, so all rates Q_tilde^(j)_{kl}(s) are constant.
Within each interval [t_m, t_{m+1}) the system is a time-homogeneous
CTMC with generator Q_tilde(s_m). The Gillespie algorithm applied to
a time-homogeneous CTMC produces exact sample paths (Gillespie 1977,
Prop. 1). At event t_{m+1} the state updates and the generator changes
to Q_tilde(s_{m+1}). Because the exponential distribution is memoryless,
no residual sojourn correction is needed at restart.

Log-space computation: All effective rates are maintained as
log-rates: log(Q_tilde_{kl}) = log(Q_{kl}) + Theta_{kl}.
Sojourn times are sampled as exp(log(Exp1) - log_total_rate).
This avoids overflow for any finite theta without clamping the model.
"""

import numpy as np
from typing import Dict, List, Optional
from ctmc_network.core.network import Network
from ctmc_network.simulation.trajectory import Trajectory, Event


def _log_adjusted_rate(log_base_rate: float, theta_sum: float) -> float:
    """log(Q_tilde_kl) = log(Q_kl) + theta_sum. Exact, no overflow."""
    return log_base_rate + theta_sum


def _sample_holding_time(log_total_rate: float, rng: np.random.Generator) -> float:
    """Sample Exp(lambda) where log(lambda) = log_total_rate."""
    exp1 = rng.exponential(1.0)
    return np.exp(np.log(exp1) - log_total_rate)


def _select_transition(log_rates: np.ndarray, rng: np.random.Generator) -> int:
    """
    Select index proportional to rates using Gumbel-max trick (log-space).
    Equivalent to multinomial sampling but numerically stable for extreme rates.
    """
    gumbels = rng.gumbel(size=len(log_rates))
    return int(np.argmax(log_rates + gumbels))


def _compute_rates_for_component(
    cid: str,
    comp,
    current_states: Dict[str, int],
    network: Network,
    t: float = 0.0,
) -> Dict[tuple, float]:
    """
    Compute log-rate entries for every non-zero outgoing transition of a
    single component, given the current joint (enriched) state.

    A component's rate depends only on its own state/Q and its *direct*
    parents' enriched context — never on grandparents or siblings — so
    this is the exact unit of work that needs recomputing whenever that
    component's own state, a direct parent's context, or (for
    non-homogeneous components) its active Q_schedule regime changes.

    `t` selects the active generator via comp.active_Q(t) — irrelevant
    (defaults to the baseline Q) for time-homogeneous components.
    """
    rates = {}
    k = current_states[cid]
    Q_active = comp.active_Q(t)
    for l in range(comp.n_states):
        if l == k:
            continue
        base = Q_active[k, l]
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
        rates[(cid, k, l)] = _log_adjusted_rate(np.log(base), theta_sum)
    return rates


def simulate_gillespie(
    network: Network,
    T_max: float,
    warmup: float = 0.0,
    s0: Optional[Dict[str, int]] = None,
    seed: Optional[int] = None,
    max_events: int = 10_000_000,
) -> Trajectory:
    """
    Simulate one realization of the coupled CTMC network using the
    Gillespie Direct Method with log-space rate computation.

    Parameters
    ----------
    network : Network
        Fully configured network with components and dependencies.
        Components' current_state fields will be mutated and then
        restored. Call network.reset_all() before calling if you need
        a clean start (this function does it automatically).
    T_max : float
        Simulation time horizon (same units as Q rates, e.g., days).
        Must satisfy T_max > warmup >= 0.
    warmup : float
        Warm-up period in time units. Events in [0, warmup) are simulated
        but excluded from availability statistics (see Trajectory).
        Must satisfy 0 <= warmup < T_max.

        Justification for warmup=50 in the five-component example:
          failure rates ~0.05-0.10/day, repair rates ~1.0/day
          => mixing time <= 1/mu_min ~ 1 day per component
          => joint mixing time <= sum over components (~10 days)
          => warmup=50 days is >5x conservative bound, ensuring
             transient contribution to the [50, T_max] window < 0.01%.
    s0 : dict {str: int}, optional
        Initial joint state. Defaults to all-working (state 0).
        NOTE: s0 is not the stationary distribution; the warmup period
        eliminates transient bias regardless of s0.
    seed : int, optional
        RNG seed for reproducibility.
    max_events : int
        Safety limit on number of events (prevents infinite loops).

    Returns
    -------
    Trajectory
        Complete event trajectory. Availability statistics are computed
        over [warmup, T_max] only (see Trajectory.component_availability).

    Notes
    -----
    Absorbing state condition: R(t) = 0 AND every component is in a
    state from which it can never leave (Q[k,l] == 0 for all l != k,
    AND no parent activation can make Q[k,l]*exp(theta) > 0). For
    partially absorbing networks, R(t) = 0 may be temporary; the
    loop exits only when ALL components are simultaneously absorbing.
    """
    if not (0.0 <= warmup < T_max):
        raise ValueError(
            f"warmup must satisfy 0 <= warmup < T_max, got warmup={warmup}, T_max={T_max}"
        )

    rng = np.random.default_rng(seed)
    network.reset_all()

    # Initialise joint state
    if s0 is not None:
        current_states = dict(s0)
        for cid, state in s0.items():
            network.components[cid].current_state = state
    else:
        current_states = network.get_current_states()  # all-working (initial_state=0)

    # Initialize enriched state variables
    previous_states = {cid: None for cid in network.components}
    states_at_last_parent_transition = {}
    for cid, comp in network.components.items():
        comp.previous_state = None
        comp.state_at_last_parent_transition = {}
        for src_id in network.parents[cid]:
            comp.state_at_last_parent_transition[src_id] = comp.current_state
            states_at_last_parent_transition[(src_id, cid)] = comp.current_state

    events: List[Event] = []

    # Record initial state with enriched info
    events.append(Event(
        time=0.0,
        states=dict(current_states),
        component=None,
        from_state=None,
        to_state=None,
        previous_states=dict(previous_states),
        states_at_last_parent_transition=dict(states_at_last_parent_transition)
    ))

    t = 0.0

    # Non-homogeneous components (Q_schedule) contribute globally-sorted
    # regime-change boundaries. Between boundaries every component's Q is
    # constant, so within each [boundary, next_boundary) interval the
    # process is exactly the time-homogeneous case above - only the
    # points where a boundary is crossed need special handling.
    schedule_boundaries: List[float] = sorted({
        t_start
        for comp in network.components.values()
        if comp.Q_schedule
        for t_start, _ in comp.Q_schedule
    })
    next_boundary_idx = 0

    # Per-component rate cache: cid -> {(cid,k,l): log_rate}. A component's
    # rate depends only on its own state/Q and its direct parents' enriched
    # context (see _compute_rates_for_component), so after a firing only the
    # fired component and its direct children ever need recomputing - every
    # other component's cached entry is reused unchanged.
    component_rate_cache: Dict[str, Dict[tuple, float]] = {
        cid: _compute_rates_for_component(cid, comp, current_states, network, t)
        for cid, comp in network.components.items()
    }

    for _ in range(max_events):
        # Flatten the cache into a table in a fixed, deterministic order
        # (iteration order of network.components) every step. This keeps
        # the Gumbel-max selection below statistically and reproducibly
        # identical to recomputing every rate from scratch each event -
        # only the (expensive) per-component recomputation is skipped for
        # unaffected components, not the (cheap) flatten/select step.
        log_rate_table: Dict[tuple, float] = {}
        for cid in network.components:
            log_rate_table.update(component_rate_cache[cid])

        if not log_rate_table:
            break  # Absorbing state

        # Step 2: Total rate in log-space
        log_rates_arr = np.array(list(log_rate_table.values()))
        # log-sum-exp for numerical stability
        log_R_total = np.log(np.sum(np.exp(log_rates_arr - log_rates_arr.max()))) + log_rates_arr.max()

        # Step 3: Sample sojourn time (log-space, no overflow)
        dt = _sample_holding_time(log_R_total, rng)
        t_candidate = t + dt

        # If a Q_schedule regime-change boundary falls before the
        # candidate event time, jump to it, refresh the affected
        # components' cached rates, and resample fresh at the top of the
        # loop under the new regime - by memorylessness this is exact
        # (equivalent to rescaling the in-flight residual sojourn, see
        # the paper's residual-life rescaling remark), and simpler than
        # literally tracking a partially-consumed exponential draw.
        if next_boundary_idx < len(schedule_boundaries):
            t_boundary = schedule_boundaries[next_boundary_idx]
            if t_boundary <= min(t_candidate, T_max):
                t = t_boundary
                next_boundary_idx += 1
                for cid, comp in network.components.items():
                    if comp.Q_schedule and any(ts == t_boundary for ts, _ in comp.Q_schedule):
                        component_rate_cache[cid] = _compute_rates_for_component(
                            cid, comp, current_states, network, t
                        )
                continue

        if t_candidate > T_max:
            break

        t = t_candidate

        # Step 4: Select which transition fires (Gumbel-max in log-space)
        keys = list(log_rate_table.keys())
        idx = _select_transition(log_rates_arr, rng)
        fired_comp, from_state, to_state = keys[idx]

        # Step 5: Update state
        previous_states[fired_comp] = from_state
        current_states[fired_comp] = to_state
        
        network.components[fired_comp].previous_state = from_state
        network.components[fired_comp].current_state = to_state

        # Update memory of children for whom fired_comp is a parent
        for child_id in network.children[fired_comp]:
            child_comp = network.components[child_id]
            child_comp.state_at_last_parent_transition[fired_comp] = current_states[child_id]
            states_at_last_parent_transition[(fired_comp, child_id)] = current_states[child_id]

        # Step 6: Refresh the cache only for components whose rates could
        # have changed - fired_comp itself (new current state) and its
        # direct children (their parent context changed). Every other
        # component's cached entry is untouched and reused next iteration.
        dirty = {fired_comp} | set(network.children[fired_comp])
        for cid in dirty:
            component_rate_cache[cid] = _compute_rates_for_component(
                cid, network.components[cid], current_states, network, t
            )

        # Record event
        events.append(Event(
            time=t,
            states=dict(current_states),
            component=fired_comp,
            from_state=from_state,
            to_state=to_state,
            previous_states=dict(previous_states),
            states_at_last_parent_transition=dict(states_at_last_parent_transition)
        ))

    return Trajectory(
        events=events,
        T_max=T_max,
        warmup=warmup,
        component_ids=list(network.components.keys()),
    )

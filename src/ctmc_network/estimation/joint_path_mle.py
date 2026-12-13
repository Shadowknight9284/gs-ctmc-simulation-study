"""
Joint path-likelihood estimation for coupling weights, without the
exogenous-parent conditioning assumption.

estimate_theta_single_parent/estimate_theta_multi_parent condition on
the realized parent path, treating it as an exogenous covariate process
(paper Section 6.2, "Conditional Likelihood Perspective"). Under mutual
or bidirectional dependencies, this conditioning is an approximation -
Section 7.4 quantifies its bias empirically (up to -44% at theta=0.25
in the paper's two-node feedback study) and Section 8.3's limitation 1
names the fix: "writing the joint density of both parent transitions
and target transitions over their joint history... eliminates the
feedback bias."

This module implements that joint density directly. For a small
sub-network and its observed Trajectory, the exact continuous-time path
log-likelihood is:

    log L(theta) = sum_i [ -Lambda_total(s_i) * dt_i ]
                 + sum_{observed transitions} log( rate(from -> to | s) )

where Lambda_total(s) is the sum of ALL active transition rates at
joint state s (computed via Network.get_all_effective_rates) and each
observed transition's rate is Network.get_effective_rate evaluated at
the state immediately preceding it. Both use the same rate machinery
the Gillespie simulator itself uses (Network.get_effective_rate), so a
component's own rate correctly depends on its parents' realized paths
- including a parent that is itself being fit as a child of the other
component, which is exactly the feedback case the exogenous estimators
approximate away.

Scope: fits a single scalar theta[k,l] weight per edge (the
"simplified scalar parameterisation" used throughout Section 6 and the
paper's illustrative examples - broadcast across all source-transition
and target-context positions the same way Network.add_dependency
broadcasts a 2D input), not independently-varying 5D enriched tensor
entries.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np


def _set_scalar_theta(network, src: str, tgt: str, k: int, l: int, value: float) -> None:
    """
    Set the scalar theta[k, l] weight on edge (src, tgt), reproducing
    Network.add_dependency's 2D-to-5D broadcast for this specific (k, l)
    pair: `value` applies at every (source_prev, source_curr) pair with
    source_curr in the source's trigger_states, for every target
    enriched-context state - the same "current-state-only" coupling
    semantics a 2D theta input encodes.

    Mutates network.edges[(src, tgt)] in place. Does not go through
    Network.add_dependency (which would raise on the edge already
    existing) and does not touch target-diagonal entries (k != l is the
    caller's responsibility, same as elsewhere in this package).
    """
    theta_tensor = network.edges[(src, tgt)]
    src_comp = network.components[src]
    for j in src_comp.trigger_states:
        theta_tensor[:, j, :, k, l] = value


def joint_path_log_likelihood(
    network,
    trajectory,
    theta_values: Sequence[float],
    edges: List[Tuple[str, str]],
    k: int = 0,
    l: int = 1,
) -> float:
    """
    Exact CTMC path log-likelihood of `trajectory` under `network`, with
    each edge in `edges` having its scalar theta[k, l] weight set to the
    corresponding value in `theta_values` (all other theta entries held
    fixed at whatever `network.edges` currently contains).

    Network.add_dependency always stores theta as a 5D tensor internally
    (a 2D input is broadcast into one at construction time - see
    Network.add_dependency's docstring), so "the scalar theta[k, l]
    weight on an edge" means every broadcast position a 2D input would
    have populated: `tensor[i, j, :, k, l]` for every source-transition
    (i, j) with j in the source's trigger_states. _set_scalar_theta
    reproduces that broadcast for a single (k, l) pair without
    re-invoking add_dependency (which would reject the edge as a
    duplicate on the second call).

    Mutates `network.edges[...]` in place for the given edges -
    intended to be called repeatedly by an optimizer, not for one-off use
    (see fit_joint_theta_mle).

    Returns
    -------
    float
        Log-likelihood, or -inf if any observed transition has zero
        probability under the given parameters (e.g. Q[k,l] == 0).
    """
    for (src, tgt), val in zip(edges, theta_values):
        _set_scalar_theta(network, src, tgt, k, l, val)

    events = trajectory.events
    n_events = len(events)
    log_lik = 0.0

    for i in range(n_events):
        t_curr = events[i].time
        t_next = events[i + 1].time if i < n_events - 1 else trajectory.T_max
        dt = t_next - t_curr
        if dt <= 0:
            continue

        current_states = events[i].states
        previous_states = events[i].previous_states
        s_at_event = events[i].states_at_last_parent_transition

        rate_table = network.get_all_effective_rates(current_states, previous_states, s_at_event)
        total_rate = sum(rate_table.values())
        log_lik += -total_rate * dt

        if i < n_events - 1:
            next_ev = events[i + 1]
            if next_ev.component is not None:
                rate = network.get_effective_rate(
                    next_ev.component, next_ev.from_state, next_ev.to_state,
                    current_states, previous_states, s_at_event,
                )
                if rate <= 0.0:
                    return -np.inf
                log_lik += np.log(rate)

    return log_lik


def fit_joint_theta_mle(
    network,
    trajectory,
    edges: List[Tuple[str, str]],
    k: int = 0,
    l: int = 1,
    initial_theta: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Numerically maximize the exact joint CTMC path likelihood over the
    theta[k, l] entries of `edges`, given one observed Trajectory.

    Unlike estimate_theta_single_parent/estimate_theta_multi_parent,
    this does not condition on any parent's path as exogenous - every
    component's rate (including a component that is itself a parent of
    another fitted edge) is evaluated through the same
    Network.get_effective_rate machinery the simulator uses, so mutual/
    bidirectional feedback is accounted for directly by the likelihood
    rather than approximated.

    Each edge in `network` must already exist (added via
    Network.add_dependency, 2D or 5D input - both end up stored as 5D,
    see _set_scalar_theta) before calling this; only its scalar [k, l]
    weight is optimized, `network.edges` is mutated in place to hold
    the fitted values on return.

    Parameters
    ----------
    network : Network
        Must already contain every component referenced by `edges`,
        with dependency edges already added via Network.add_dependency.
    trajectory : Trajectory
        One observed (simulated or real, via
        experiments.real_data.reconstruct_enriched_trajectory)
        trajectory over the full network.
    edges : list of (source_id, target_id)
        Which edges' theta[k, l] entries to fit jointly.
    k, l : int
        Target transition pair (same k, l for every edge).
    initial_theta : np.ndarray, optional
        Starting point for optimization. Defaults to all zeros.

    Returns
    -------
    theta_hat : np.ndarray, shape (len(edges),)
        Jointly-fitted theta[k, l] for each edge, in `edges` order.
    theta_se : np.ndarray, shape (len(edges),)
        Standard errors from the numerically-differentiated Hessian of
        the log-likelihood at theta_hat.
    """
    from scipy.optimize import minimize

    for src, tgt in edges:
        if (src, tgt) not in network.edges:
            raise ValueError(
                f"Edge ({src!r}, {tgt!r}) not found in network.edges - "
                "add it via Network.add_dependency before fitting."
            )

    if initial_theta is None:
        initial_theta = np.zeros(len(edges))

    def neg_log_lik(theta_values):
        ll = joint_path_log_likelihood(network, trajectory, theta_values, edges, k, l)
        return -ll if np.isfinite(ll) else 1e10

    result = minimize(neg_log_lik, initial_theta, method='Nelder-Mead',
                       options={'xatol': 1e-6, 'fatol': 1e-8, 'maxiter': 2000})
    theta_hat = result.x

    hessian = _numerical_hessian(neg_log_lik, theta_hat)
    try:
        cov = np.linalg.inv(hessian)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        se = np.full(len(edges), np.nan)

    # Leave network.edges holding the fitted values (last evaluation may
    # not be exactly theta_hat if the Hessian probe ran after it).
    joint_path_log_likelihood(network, trajectory, theta_hat, edges, k, l)

    return theta_hat, se


def _numerical_hessian(f, x, eps: float = 1e-3) -> np.ndarray:
    """Central-difference Hessian of scalar function f at point x."""
    n = len(x)
    hessian = np.zeros((n, n))
    fx = f(x)
    for i in range(n):
        for j in range(i, n):
            x_pp, x_pm, x_mp, x_mm = x.copy(), x.copy(), x.copy(), x.copy()
            x_pp[i] += eps; x_pp[j] += eps
            x_pm[i] += eps; x_pm[j] -= eps
            x_mp[i] -= eps; x_mp[j] += eps
            x_mm[i] -= eps; x_mm[j] -= eps
            if i == j:
                x_p, x_m = x.copy(), x.copy()
                x_p[i] += eps
                x_m[i] -= eps
                hessian[i, j] = (f(x_p) - 2 * fx + f(x_m)) / (eps ** 2)
            else:
                val = (f(x_pp) - f(x_pm) - f(x_mp) + f(x_mm)) / (4 * eps ** 2)
                hessian[i, j] = val
                hessian[j, i] = val
    return hessian

"""
Build a small dependency graph: an upstream "generator" component whose
failure increases a downstream "transformer" component's failure rate.

This is the core modeling idea in ctmc_network: when the generator
enters a trigger state (here, state 1 = "failed"), the transformer's
transition rates get scaled by exp(theta) rather than modified
additively - this keeps rates non-negative for any real theta.

Run:
    python examples/02_dependent_network.py
"""
import numpy as np

from ctmc_network import Component, Network, simulate_gillespie

Q_generator = np.array([
    [-0.05, 0.05],
    [0.50, -0.50],
])
Q_transformer = np.array([
    [-0.02, 0.02],
    [0.30, -0.30],
])

network = Network()
network.add_component(Component("generator", Q_generator, trigger_states={1},
                                 state_labels=["working", "failed"]))
network.add_component(Component("transformer", Q_transformer, trigger_states={1},
                                 state_labels=["working", "failed"]))

# theta[k, l] = log-rate multiplier applied to the transformer's k -> l
# transition while the generator is in a trigger state. theta=0.7 means
# the transformer's failure rate (0 -> 1) is multiplied by exp(0.7) ~ 2x
# while the generator is down.
theta = np.array([
    [0.0, 0.7],   # working -> failed: amplified
    [0.0, 0.0],   # failed -> working: unaffected
])
network.add_dependency("generator", "transformer", theta)

trajectory = simulate_gillespie(network, T_max=50_000.0, warmup=500.0, seed=0)

print(f"generator availability:   {trajectory.component_availability('generator'):.5f}")
print(f"transformer availability: {trajectory.component_availability('transformer'):.5f}")
print(f"system availability:      {trajectory.system_availability():.5f}")

cascades = trajectory.detect_cascades(
    trigger_states={"generator": {1}},
    valid_edges=[("generator", "transformer")],
    time_window=5.0,
)
print(f"cascade events detected:  {len(cascades)}")

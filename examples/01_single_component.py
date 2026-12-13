"""
Simplest possible ctmc_network example: one 2-state component, no
dependencies. Simulates it and checks the simulated availability
against the exact analytical steady-state value.

Run:
    python examples/01_single_component.py
"""
import numpy as np

from ctmc_network import Component, Network, simulate_gillespie, steady_state_availability_2state

# Q is a generator matrix: off-diagonal entries are transition rates,
# each row sums to zero. Here: state 0 = "working", state 1 = "failed".
#   working -> failed at rate 0.1/day
#   failed  -> working (repaired) at rate 0.5/day
Q = np.array([
    [-0.1, 0.1],
    [0.5, -0.5],
])

component = Component("pump_1", Q, trigger_states={1}, state_labels=["working", "failed"])

network = Network()
network.add_component(component)

trajectory = simulate_gillespie(network, T_max=50_000.0, seed=0)

simulated = trajectory.component_availability("pump_1")
analytical = steady_state_availability_2state(Q)

print(f"Simulated availability:  {simulated:.5f}")
print(f"Analytical availability: {analytical:.5f}")
print(f"Absolute error:           {abs(simulated - analytical):.5f}")

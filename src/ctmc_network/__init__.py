"""
ctmc_network: Graph-Structured CTMC Cascade Failure Model.
"""

from ctmc_network.core.component import Component
from ctmc_network.core.network import Network
from ctmc_network.core.validators import validate_generator, steady_state_availability_2state
from ctmc_network.simulation.gillespie import simulate_gillespie
from ctmc_network.simulation.trajectory import Trajectory, Event
from ctmc_network.simulation.batch import run_batch

__version__ = "0.1.0"

__all__ = [
    "Component",
    "Network",
    "simulate_gillespie",
    "Trajectory",
    "Event",
    "run_batch",
    "validate_generator",
    "steady_state_availability_2state",
]

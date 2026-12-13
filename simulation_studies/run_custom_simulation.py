"""
CTMC Network Playground: Custom Simulation and Visualization Runner.

You can edit this script directly in your IDE to define your own network components,
baseline rate matrices, and 5D coupling tensors. Running the script will execute
the simulation and output trajectory plots, rate evolution heatmaps, and animated GIFs
directly to the 'output/' folder.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Ensure the package is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))


from ctmc_network.core.network import Network
from ctmc_network.core.component import Component
from ctmc_network.simulation.gillespie import simulate_gillespie
from ctmc_network.visualization.trajectory_plot import plot_trajectory
from ctmc_network.visualization.dynamic_plots import plot_simulation_animation, plot_rate_matrix_evolution

def main():
    # Create the output directory if it doesn't exist
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    
    print("=" * 60)
    print("           CTMC NETWORK CUSTOM SIMULATION RUNNER")
    print("=" * 60)

    # -------------------------------------------------------------------------
    # STEP 1: DEFINE YOUR COMPONENTS (Baseline Q matrices)
    # -------------------------------------------------------------------------
    # A Component represents a node in the network.
    # - component_id: A unique name (e.g. 'A', 'B', 'C')
    # - Q: The baseline rate generator matrix. Must be square, off-diagonals >= 0,
    #      and rows must sum to exactly 0.
    # - trigger_states: The physical state indices that influence downstream children.
    # - state_labels: Optional human-readable labels for the states.
    # -------------------------------------------------------------------------
    print("\n[Step 1] Constructing custom components...")
    
    # Example component A (2 physical states)
    # Failure rate (0->1) = 0.08 / day. Repair rate (1->0) = 1.0 / day.
    Q_A = np.array([
        [-0.08,  0.08],
        [ 1.00, -1.00]
    ])
    comp_A = Component(
        component_id='A',
        Q=Q_A,
        trigger_states={1},  # State 1 (failed) triggers stress on children
        state_labels=['working', 'failed']
    )
    
    # Example component B (2 physical states)
    Q_B = np.array([
        [-0.01,  0.01],
        [ 1.00, -1.00]
    ])
    comp_B = Component(
        component_id='B',
        Q=Q_B,
        trigger_states={1},
        state_labels=['working', 'failed']
    )
    
    # Example component C (2 physical states)
    Q_C = np.array([
        [-0.002,  0.002],
        [ 1.000, -1.000]
    ])
    comp_C = Component(
        component_id='C',
        Q=Q_C,
        trigger_states={1},
        state_labels=['working', 'failed']
    )

    # -------------------------------------------------------------------------
    # STEP 2: INITIALIZE THE NETWORK AND ADD COMPONENTS
    # -------------------------------------------------------------------------
    print("\n[Step 2] Initializing the network...")
    net = Network()
    net.add_component(comp_A)
    net.add_component(comp_B)
    net.add_component(comp_C)

    # -------------------------------------------------------------------------
    # STEP 3: DEFINE COUPLING DEPENDENCIES (2D or 5D Tensors)
    # -------------------------------------------------------------------------
    # You can specify two types of coupling:
    # Option A (Legacy 2D): A standard log-rate matrix of shape (m_tgt, m_tgt).
    #            This adds the log-rate adjustments only when the parent is in
    #            its current trigger state.
    # Option B (New 5D): A tensor of shape (m_src, m_src, m_tgt, m_tgt, m_tgt).
    #            Allows target rate matrices to be adjusted dynamically based on:
    #            [src_prev, src_curr, tgt_state_at_parent_transition, tgt_curr, tgt_next]
    # -------------------------------------------------------------------------
    print("\n[Step 3] Adding coupling dependencies...")
    
    # --- Example 1: 5D Tensor Coupling (A -> B) ---
    # Shape: (m_A, m_A, m_B, m_B, m_B) -> (2, 2, 2, 2, 2)
    theta_A_B = np.zeros((2, 2, 2, 2, 2))
    
    # When A transitions 0 -> 1 (fails) while B is working (state 0):
    # Scale B's 0 -> 1 failure rate by exp(4.0) ≈ 54.6 times.
    theta_A_B[0, 1, 0, 0, 1] = 4.0
    
    net.add_dependency('A', 'B', theta_A_B)
    
    # --- Example 2: Backward-Compatible 2D Coupling (B -> C) ---
    # Standard 2D matrix of shape (m_C, m_C) -> (2, 2).
    # We increase C's 0 -> 1 failure rate by exp(4.5) ≈ 90 times when B is in failed state.
    theta_B_C_2d = np.array([
        [0.0, 4.5],
        [0.0, 0.0]
    ])
    
    net.add_dependency('B', 'C', theta_B_C_2d)

    # -------------------------------------------------------------------------
    # STEP 4: EXECUTE GILLESPIE SIMULATION
    # -------------------------------------------------------------------------
    # - T_max: Total simulation days / time units.
    # - seed: RNG seed for reproducibility.
    # - warmup: Excludes the initial transient period from availability stats.
    # -------------------------------------------------------------------------
    T_max = 120.0
    seed = 42
    print(f"\n[Step 4] Running Gillespie simulation (T_max={T_max} days, seed={seed})...")
    
    traj = simulate_gillespie(net, T_max=T_max, seed=seed)
    print(f"-> Simulation completed successfully with {len(traj.events)} logged events.")

    # -------------------------------------------------------------------------
    # STEP 5: GENERATE AND EXPORT VISUAL DIAGNOSTICS
    # -------------------------------------------------------------------------
    print("\n[Step 5] Rendering and saving visualizations...")
    
    # 1. State Trajectory Plot
    traj_path = output_dir / "custom_trajectory.png"
    print(f" - Saving physical trajectory step-plot to: {traj_path}")
    plot_trajectory(traj, save_path=traj_path)
    
    # 2. Rate Evolution Heatmap
    rate_path = output_dir / "custom_rate_evolution.png"
    print(f" - Saving failure rate evolution heatmap to: {rate_path}")
    plot_rate_matrix_evolution(net, traj, save_path=rate_path)
    
    # 3. Animated Simulation GIF (with live rate heatmap)
    anim_path = output_dir / "custom_simulation.gif"
    print(f" - Saving animated simulation GIF (takes a moment) to: {anim_path}")
    plot_simulation_animation(
        net,
        traj,
        save_path=anim_path,
        with_heatmap=True,
        n_frames=150,
        fps=12
    )

    print("\n" + "=" * 60)
    print("SUCCESS: All custom simulations and plots generated successfully!")
    print("Open the 'output/' folder in your workspace to view them.")
    print("=" * 60)

if __name__ == "__main__":
    main()

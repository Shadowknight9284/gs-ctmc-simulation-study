"""
Random Fully Connected CTMC Network Simulation.
Constructs a 6-component fully connected network where:
- Number of states per component is random in [2, 4].
- Baseline generator matrices Q are random and strictly ergodic.
- Edge weights are 5D coupling tensors with Normal(0, 0.15^2) random weights.
Runs a simulation for exactly 1000 event steps and exports visuals to the 'output/' directory.
"""

import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path

# Ensure package is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))


from ctmc_network.core.network import Network
from ctmc_network.core.component import Component
from ctmc_network.simulation.gillespie import simulate_gillespie
from ctmc_network.visualization.trajectory_plot import plot_trajectory
from ctmc_network.visualization.dynamic_plots import plot_simulation_animation, plot_rate_matrix_evolution

def run_random_fc_sim(seed: int = 42):
    print("=" * 60)
    print(f"   RANDOM FULLY CONNECTED CTMC SIMULATOR (SEED={seed})")
    print("=" * 60)
    
    rng = np.random.default_rng(seed)
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    
    # 1. Generate 6 random components with 2-4 states and ergodic Q matrices
    print("\n[Step 1] Constructing 6 random ergodic components...")
    net = Network()
    component_ids = [f"C{i}" for i in range(1, 7)]
    m_states = {}
    
    for cid in component_ids:
        # Number of physical states: randomly select 2, 3, or 4
        m = int(rng.choice([2, 3, 4]))
        m_states[cid] = m
        
        # Ergodic random baseline Q:
        # Generate positive off-diagonal rates in [0.05, 0.3] to prevent absorbing states
        Q = rng.uniform(0.05, 0.3, size=(m, m))
        np.fill_diagonal(Q, 0.0)
        # Recalculate diagonal entries to guarantee row sum is exactly 0
        for r in range(m):
            Q[r, r] = -np.sum(Q[r, :])
            
        comp = Component(
            component_id=cid,
            Q=Q,
            trigger_states=set(range(1, m)),  # Non-zero states represent degraded/failed states
            state_labels=[f"S{s}" for s in range(m)]
        )
        net.add_component(comp)
        print(f" -> Created component '{cid}' with {m} states.")
        
    # 2. Add fully connected directed edges with random normal 5D coupling weights
    # 6 components => 30 directed edges
    print("\n[Step 2] Adding 30 fully-connected directed edges with random 5D tensors...")
    for src in component_ids:
        for tgt in component_ids:
            if src == tgt:
                continue
            
            m_src = m_states[src]
            m_tgt = m_states[tgt]
            
            # Generate random coupling factors from a Normal distribution with smallish variance (stddev = 0.15)
            # This ensures rates are modulated by factors of exp(±0.3) ≈ 0.7 - 1.3
            theta = rng.normal(0.0, 0.15, size=(m_src, m_src, m_tgt, m_tgt, m_tgt))
            
            # Enforce target diagonal constraints internally in add_dependency
            net.add_dependency(src, tgt, theta)
            
    # 3. Run the simulation
    # We set max_events=1000 to capture exactly 1000 state transition steps
    print(f"\n[Step 3] Running simulation for exactly 1000 event steps...")
    traj = simulate_gillespie(net, T_max=1000.0, seed=seed, max_events=1000)
    print(f" -> Completed simulation. Logged {len(traj.events)} steps over {traj.events[-1].time:.2f} days.")
    
    # 4. Generate visual diagnostics
    print("\n[Step 4] Generating visualizations...")
    
    # Trajectory Plot
    traj_path = output_dir / "fc_random_trajectory.png"
    print(f" - Saving trajectory plot to: {traj_path}")
    plot_trajectory(traj, save_path=traj_path)
    
    # Rate Evolution Heatmap Plot
    rate_path = output_dir / "fc_random_rate_evolution.png"
    print(f" - Saving Failure Rate Evolution Heatmap to: {rate_path}")
    plot_rate_matrix_evolution(net, traj, save_path=rate_path)
    
    # Dynamic Animated GIF
    anim_path = output_dir / "fc_random_simulation.gif"
    print(f" - Saving animated simulation GIF (150 frames) to: {anim_path}")
    plot_simulation_animation(
        net,
        traj,
        save_path=anim_path,
        with_heatmap=True,
        n_frames=150,
        fps=12
    )
    
    print("\n" + "=" * 60)
    print("SUCCESS: 6-component fully connected simulation completed successfully!")
    print("Check the 'output/' directory to view the generated assets.")
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Random Fully Connected CTMC Simulation")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42)")
    args = parser.parse_args()
    
    run_random_fc_sim(seed=args.seed)

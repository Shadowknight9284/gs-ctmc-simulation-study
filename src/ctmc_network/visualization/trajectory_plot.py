"""
Figure 2: Step plot of a single simulated trajectory.
Each component shown as a separate row with state vs. time.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path
from typing import Optional
from ctmc_network.simulation.trajectory import Trajectory


def plot_trajectory(
    traj: Trajectory,
    save_path: Optional[Path] = None,
    figsize: tuple = (14, 8),
) -> None:
    """
    Plot all component states over time as step functions.

    State 0 (working) shown in blue, state 1 (failed) in red.
    Cascade events highlighted with vertical dashed lines.
    """
    df = traj.to_dataframe()
    comp_ids = traj.component_ids
    n_comp = len(comp_ids)

    fig, axes = plt.subplots(n_comp, 1, figsize=figsize, sharex=True)
    if n_comp == 1:
        axes = [axes]

    colors = {0: '#2196F3', 1: '#F44336'}
    state_labels = {0: 'Working', 1: 'Failed'}

    for ax, cid in zip(axes, comp_ids):
        times = df['time'].values
        states = df[f'state_{cid}'].values

        # Step plot
        for i in range(len(times) - 1):
            color = colors.get(states[i], '#888888')
            ax.fill_between([times[i], times[i+1]], 0, 1,
                             color=color, alpha=0.7, step='post')
            ax.step([times[i], times[i+1]], [states[i], states[i]],
                    where='post', color='black', linewidth=1.5)

        ax.set_yticks([0, 1])
        ax.set_yticklabels(['Working', 'Failed'], fontsize=9)
        ax.set_ylabel(cid, fontsize=10, fontweight='bold', rotation=0, labelpad=30)
        ax.set_ylim(-0.1, 1.1)
        ax.grid(axis='x', alpha=0.3)

    axes[-1].set_xlabel('Time (days)', fontsize=11)
    fig.suptitle('Figure 3: Simulated System Trajectory\n'
                 '(Single realization, dependent CTMC model)',
                 fontsize=12, fontweight='bold')

    blue_patch = mpatches.Patch(color='#2196F3', alpha=0.7, label='Working (state 0)')
    red_patch = mpatches.Patch(color='#F44336', alpha=0.7, label='Failed (state 1)')
    fig.legend(handles=[blue_patch, red_patch], loc='upper right', fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

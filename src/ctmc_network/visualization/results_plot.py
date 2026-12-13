"""
Figure 3: Availability comparison bar chart (independent vs. dependent).
"""
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple


def plot_availability_comparison(
    indep_avail: Dict[str, float],
    dep_avail: Dict[str, float],
    dep_ci: Dict[str, Tuple[float, float]],
    indep_sys: float,
    dep_sys: float,
    dep_sys_ci: Tuple[float, float],
    save_path: Optional[Path] = None,
    figsize: tuple = (12, 6),
) -> None:
    """
    Grouped bar chart comparing independent vs. dependent availability.
    Error bars show 95% Monte Carlo confidence intervals for dependent model.
    """
    comp_ids = list(indep_avail.keys()) + ['SYSTEM']
    x = np.arange(len(comp_ids))
    width = 0.35

    indep_vals = [indep_avail[cid] for cid in indep_avail] + [indep_sys]
    dep_vals = [dep_avail[cid] for cid in indep_avail] + [dep_sys]
    dep_err = [
        [dep_avail[cid] - dep_ci[cid][0] for cid in indep_avail] + [dep_sys - dep_sys_ci[0]],
        [dep_ci[cid][1] - dep_avail[cid] for cid in indep_avail] + [dep_sys_ci[1] - dep_sys],
    ]

    fig, ax = plt.subplots(figsize=figsize)
    bars1 = ax.bar(x - width/2, indep_vals, width, label='Independent model',
                    color='#4472C4', alpha=0.85)
    bars2 = ax.bar(x + width/2, dep_vals, width, label='Dependent model',
                    color='#ED7D31', alpha=0.85,
                    yerr=dep_err, capsize=5, error_kw={'linewidth': 1.5})

    ax.set_xlabel('Component', fontsize=11)
    ax.set_ylabel('Steady-State Availability', fontsize=11)
    ax.set_title('Figure 2: Component and System Availability\n'
                 'Independent vs. Dependent CTMC Model\n'
                 '(Error bars: 95% Monte Carlo CI, N=10,000)',
                 fontsize=11, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(comp_ids, fontsize=10)
    ax.set_ylim(0.5, 1.05)
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, alpha=0.4)
    ax.set_axisbelow(True)

    # Annotate deltas
    for i, (iv, dv) in enumerate(zip(indep_vals, dep_vals)):
        delta = dv - iv
        color = 'red' if delta < 0 else 'green'
        ax.annotate(f'{delta:+.3f}', xy=(x[i] + width/2, max(iv, dv) + 0.005),
                    ha='center', va='bottom', fontsize=8, color=color)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_cascade_distribution(
    cascades: list,
    save_path: Optional[Path] = None,
    figsize: tuple = (10, 6),
) -> None:
    """
    Plot cascade size or delay distribution.
    """
    fig, ax = plt.subplots(figsize=figsize)
    if not cascades:
        ax.text(0.5, 0.5, "No cascades detected", ha='center', va='center')
    else:
        delays = [c['delay'] for c in cascades]
        ax.hist(delays, bins=20, color='#ED7D31', alpha=0.85, edgecolor='black')
        ax.set_xlabel('Cascade Delay (days)')
        ax.set_ylabel('Frequency')
        ax.set_title('Figure 4: Cascade Delay Distribution')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

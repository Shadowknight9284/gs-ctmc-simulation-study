"""
Figure 1: Directed graph of the component network.
Uses NetworkX + Matplotlib. Nodes colored by type, edges labeled with theta values.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
try:
    import networkx as nx
except ImportError:
    raise ImportError("pip install networkx")

from pathlib import Path
from typing import Optional
from ctmc_network.core.network import Network


def plot_network(
    network: Network,
    save_path: Optional[Path] = None,
    figsize: tuple = (10, 7),
) -> None:
    """
    Draw the directed dependency graph.

    Nodes: component IDs with steady-state availability shown.
    Edges: labeled with theta[0,1] (failure→failure log-rate modifier).
    """
    G = nx.DiGraph()
    for cid in network.components:
        G.add_node(cid)
    for (src, tgt), theta in network.edges.items():
        # theta is always stored 5D (src_prev, src_curr, tgt_at_last_parent_event,
        # k, l) - see Network.add_dependency. A representative scalar for the
        # edge label is the [0,1] target transition evaluated at the source's
        # first trigger state; for the common 2D-broadcast case this is exact
        # (uniform across the other three axes), for a genuinely non-uniform
        # 5D tensor it is one representative slice.
        src_comp = network.components[src]
        j_trigger = next(iter(src_comp.trigger_states))
        theta_01 = float(theta[0, j_trigger, 0, 0, 1])
        G.add_edge(src, tgt, weight=theta_01,
                   label=f'θ={theta_01:+.2f}')

    fig, ax = plt.subplots(figsize=figsize)
    pos = nx.spring_layout(G, seed=42)

    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=1500,
                           node_color='#4472C4', alpha=0.9)
    nx.draw_networkx_labels(G, pos, ax=ax,
                            font_color='white', font_weight='bold', font_size=11)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='#333333',
                           arrows=True, arrowsize=25,
                           connectionstyle='arc3,rad=0.1', width=2)
    edge_labels = nx.get_edge_attributes(G, 'label')
    nx.draw_networkx_edge_labels(G, pos, edge_labels, ax=ax, font_size=9)

    ax.set_title('Figure 1: Dependency Graph G=(V,E)\n'
                 'Node labels: component ID | Edge labels: θ[0,1] value',
                 fontsize=12, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

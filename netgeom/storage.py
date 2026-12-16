"""Save and load an ensemble of graphs as one compressed .npz file.

Edges of all realizations are stored in one array; ``offsets[i]:offsets[i+1]``
selects the edges of realization i. Nodes are 0..n_nodes[i]-1.
"""
from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np


def save_graphs(path: Path, graphs: list[nx.Graph], extra: dict | None = None) -> None:
    edges = [np.array(G.edges(), dtype=np.int32).reshape(-1, 2) for G in graphs]
    offsets = np.concatenate([[0], np.cumsum([len(e) for e in edges])])
    np.savez_compressed(path, edges=np.concatenate(edges), offsets=offsets,
                        n_nodes=np.array([G.number_of_nodes() for G in graphs]), **(extra or {}))


def load_graphs(path: Path) -> list[nx.Graph]:
    z = np.load(path)
    graphs = []
    for i, n in enumerate(z["n_nodes"]):
        G = nx.Graph()
        G.add_nodes_from(range(int(n)))
        G.add_edges_from(z["edges"][z["offsets"][i]:z["offsets"][i + 1]].tolist())
        graphs.append(G)
    return graphs

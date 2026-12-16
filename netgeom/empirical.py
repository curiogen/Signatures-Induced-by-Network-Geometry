"""Loading empirical networks and drawing connected subsamples."""
from __future__ import annotations

from collections import deque
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


def load_edgelist(path: Path) -> nx.Graph:
    """Read a SNAP edge list (whitespace-separated, '#' comments) or a CSV with a
    header row. Edges are made undirected, self-loops are removed and only the
    largest connected component is kept."""
    path = Path(path)
    if path.suffix == ".csv":
        e = pd.read_csv(path)
        G = nx.from_pandas_edgelist(e, source=e.columns[0], target=e.columns[1])
    else:
        G = nx.read_edgelist(path, nodetype=int, comments="#")
    G = nx.Graph(G)                                   # undirected, no multi-edges
    G.remove_edges_from(nx.selfloop_edges(G))
    lcc = max(nx.connected_components(G), key=len)
    return G.subgraph(lcc).copy()


def bfs_nodes(G: nx.Graph, n: int, rng: np.random.Generator) -> list:
    """Nodes reached by a breadth-first search of size n from a uniformly random
    start node, visiting neighbours in random order."""
    nodes = list(G.nodes())
    start = nodes[rng.integers(len(nodes))]
    visited, queue = {start}, deque([start])
    while queue and len(visited) < n:
        v = queue.popleft()
        nbrs = list(G.neighbors(v))
        rng.shuffle(nbrs)
        for u in nbrs:
            if u not in visited:
                visited.add(u)
                queue.append(u)
                if len(visited) == n:
                    break
    if len(visited) < n:
        raise RuntimeError("component smaller than the requested subsample")
    return sorted(visited)


def bfs_subsample(G: nx.Graph, n: int, rng: np.random.Generator) -> nx.Graph:
    """Connected subsample of n nodes: the subgraph induced by ``bfs_nodes``
    (the procedure of the original citation and e-mail scripts, here applied to
    the whole largest component of every dataset). Nodes are relabelled 0..n-1
    in increasing order of their original ids, and edges are stored sorted, so
    the result does not depend on set iteration order."""
    nodes = bfs_nodes(G, n, rng)
    label = {v: i for i, v in enumerate(nodes)}
    H = nx.Graph()
    H.add_nodes_from(range(len(nodes)))
    H.add_edges_from(sorted((min(label[a], label[b]), max(label[a], label[b])) for a, b in G.subgraph(nodes).edges()))
    return H

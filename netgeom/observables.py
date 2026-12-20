"""Structural observables, defined once and used for every network.

All observables are computed on the largest connected component (LCC) so that
synthetic graphs, empirical subsamples and null models are measured in exactly
the same way. The fraction of nodes in the LCC is returned separately as
``lcc_fraction`` and is not used as an observable.

Sampling (path lengths, four-point delta) and community detection use a seed,
so the same graph always gives the same values.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import scipy.sparse as sps
from scipy.sparse.linalg import eigsh

# Order used in every table and figure.
OBSERVABLES = [
    "mean_degree", "degree_cv", "max_degree_frac", "degree_assortativity", "mean_core_number",
    "transitivity", "avg_local_clustering", "deg_clust_corr", "mean_edge_jaccard",
    "modularity", "community_size_cv", "avg_path_length", "eff_diameter_90",
    "spectral_radius_ratio", "four_point_delta",
]

# Short definitions shown in the supplementary table.
DEFINITIONS = {
    "mean_degree": "mean degree 2m/n",
    "degree_cv": "coefficient of variation of the degree (s.d. / mean)",
    "max_degree_frac": "largest degree / (n - 1)",
    "degree_assortativity": "Pearson correlation of degrees at the two ends of an edge",
    "mean_core_number": "mean over nodes of the core number (largest k such that the node belongs to the k-core)",
    "transitivity": "3 x triangles / connected triples",
    "avg_local_clustering": "mean local clustering coefficient (nodes of degree < 2 count as 0)",
    "deg_clust_corr": "Pearson correlation between node degree and local clustering",
    "mean_edge_jaccard": "mean over edges (u, v) of |N(u) & N(v)| / |N(u) | N(v)|",
    "modularity": "modularity of the Louvain partition",
    "community_size_cv": "coefficient of variation of Louvain community sizes",
    "avg_path_length": "mean shortest-path length (BFS from up to 200 random sources)",
    "eff_diameter_90": "effective diameter: distance within which 90 % of the same node pairs lie, linearly interpolated between integer hops",
    "spectral_radius_ratio": "largest adjacency eigenvalue / mean degree",
    "four_point_delta": "mean Gromov four-point delta over 2000 random node quadruples (hops)",
}

LABELS = {  # human-readable names for figures
    "mean_degree": "mean degree", "degree_cv": "degree CV", "max_degree_frac": "max degree / (n−1)",
    "degree_assortativity": "assortativity", "mean_core_number": "mean core number", "transitivity": "transitivity",
    "avg_local_clustering": "local clustering", "deg_clust_corr": "degree–clustering corr.",
    "mean_edge_jaccard": "edge Jaccard", "modularity": "modularity", "community_size_cv": "community-size CV",
    "avg_path_length": "path length", "eff_diameter_90": "eff. diameter", "spectral_radius_ratio": "spectral radius / mean deg.",
    "four_point_delta": "four-point δ",
}


def largest_component(G: nx.Graph) -> nx.Graph:
    """LCC relabelled 0..n-1 (node order follows G)."""
    lcc = max(nx.connected_components(G), key=len)
    return nx.convert_node_labels_to_integers(G.subgraph(lcc).copy())


def four_point_delta(dist: np.ndarray, rng: np.random.Generator, n_quadruples: int = 2000) -> float:
    """Mean Gromov four-point delta.

    For nodes x, y, z, w form the three pair-sums
    S1 = d(x,y) + d(z,w), S2 = d(x,z) + d(y,w), S3 = d(x,w) + d(y,z);
    with S_a >= S_b >= S_c, delta = (S_a - S_b) / 2. Small delta means
    tree-like (negatively curved) distances.
    """
    n = dist.shape[0]
    q = np.array([rng.choice(n, 4, replace=False) for _ in range(n_quadruples)])
    x, y, z, w = q.T
    sums = np.sort(np.stack([dist[x, y] + dist[z, w], dist[x, z] + dist[y, w], dist[x, w] + dist[y, z]]), axis=0)
    return float(np.mean((sums[2] - sums[1]) / 2.0))


def effective_diameter(distances: np.ndarray, q: float = 0.9) -> float:
    """Distance within which a fraction q of node pairs lie, interpolating the
    cumulative distribution linearly between integer hop counts (the effective
    diameter of Leskovec, Kleinberg & Faloutsos 2005). Unlike a plain percentile
    of integer distances it varies continuously between networks."""
    hops = np.arange(0, int(distances.max()) + 1)
    cdf = np.array([np.mean(distances <= h) for h in hops])      # cdf[0] = 0 (no zero distances)
    h = int(np.searchsorted(cdf, q))                               # first hop with cdf >= q
    return float(h - 1 + (q - cdf[h - 1]) / (cdf[h] - cdf[h - 1]))


def compute_observables(G: nx.Graph, seed: int, n_sources: int = 200, n_delta_nodes: int = 100) -> dict:
    """All observables of one graph. Returns a dict with ``lcc_fraction`` plus OBSERVABLES."""
    rng = np.random.default_rng(seed)
    N = G.number_of_nodes()
    if G.number_of_edges() == 0:
        return {"lcc_fraction": 1.0 / max(N, 1), **{k: np.nan for k in OBSERVABLES}}
    H = largest_component(G)
    n = H.number_of_nodes()
    deg = np.array([d for _, d in H.degree()], dtype=float)
    out = {"lcc_fraction": n / N}

    # degree structure
    out["mean_degree"] = deg.mean()
    out["degree_cv"] = deg.std() / deg.mean()
    out["max_degree_frac"] = deg.max() / max(n - 1, 1)
    out["degree_assortativity"] = nx.degree_assortativity_coefficient(H) if deg.std() > 0 else np.nan
    out["mean_core_number"] = float(np.mean(list(nx.core_number(H).values())))

    # triangles and neighbourhood overlap
    out["transitivity"] = nx.transitivity(H)
    clust = nx.clustering(H)
    c = np.array([clust[i] for i in range(n)])
    out["avg_local_clustering"] = c.mean()
    out["deg_clust_corr"] = float(np.corrcoef(deg, c)[0, 1]) if (deg.std() > 0 and c.std() > 0) else np.nan
    A = nx.to_scipy_sparse_array(H, nodelist=range(n), dtype=float, format="csr")
    u, v = sps.triu(A, 1).nonzero()
    common = np.asarray((A @ A)[u, v]).ravel()          # number of shared neighbours of each edge
    out["mean_edge_jaccard"] = float(np.mean(common / (deg[u] + deg[v] - common)))

    # communities
    comms = nx.community.louvain_communities(H, seed=int(seed % (2**31 - 1)))
    sizes = np.array([len(x) for x in comms], dtype=float)
    out["modularity"] = nx.community.modularity(H, comms)
    out["community_size_cv"] = sizes.std() / sizes.mean()

    # distances
    sources = np.arange(n) if n <= n_sources else rng.choice(n, n_sources, replace=False)
    d = []
    for s in sources:
        d.extend(x for x in nx.single_source_shortest_path_length(H, int(s)).values() if x > 0)
    d = np.asarray(d, dtype=float)
    out["avg_path_length"] = d.mean()
    out["eff_diameter_90"] = effective_diameter(d)

    # spectrum of the adjacency matrix (fixed start vector => deterministic)
    lam = eigsh(A, k=1, which="LA", return_eigenvectors=False, v0=np.ones(n))[0] if n > 300 \
        else np.linalg.eigvalsh(A.toarray())[-1]
    out["spectral_radius_ratio"] = float(lam / deg.mean())

    # tree-likeness of the shortest-path metric
    pick = np.arange(n) if n <= n_delta_nodes else rng.choice(n, n_delta_nodes, replace=False)
    dist = np.array([[0] * len(pick)] * len(pick), dtype=float)
    for a, s in enumerate(pick):
        lengths = nx.single_source_shortest_path_length(H, int(s))
        dist[a] = [lengths[int(t)] for t in pick]
    out["four_point_delta"] = four_point_delta(dist, rng) if len(pick) >= 4 else np.nan
    return out

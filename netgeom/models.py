"""Network models used in the study.

Every generator takes an explicit ``numpy.random.Generator`` so that each
network can be reproduced from a recorded seed. Parameters that are meant to
be controlled (mean degree k, exponent gamma, temperature T, ...) are checked
in ``tests/test_models.py``.

Models
------
hyperbolic_graph   static popularity-similarity (PSO) snapshot in the hyperbolic plane
waxman_graph       Euclidean random geometric graph with exponential distance decay
er_graph           Erdos-Renyi G(n, m): same size and number of edges, no other structure
degree_preserving  double-edge-swap randomization of a given graph (keeps every degree)
"""
from __future__ import annotations

import networkx as nx
import numpy as np


# --------------------------------------------------------------------------- hyperbolic
def pso_beta(gamma: float) -> float:
    """Popularity-fading exponent beta for a target degree exponent gamma.

    In the PSO model the degree distribution follows P(k) ~ k^(-gamma) with
    gamma = 1 + 1/beta (Papadopoulos et al., Nature 2012), so beta = 1/(gamma - 1).
    Valid for gamma >= 2 (0 < beta <= 1).
    """
    if gamma < 2:
        raise ValueError("gamma must be >= 2 for the PSO model")
    return 1.0 / (gamma - 1.0)


def hyperbolic_radii(N: int, gamma: float) -> np.ndarray:
    """Final radial coordinates of nodes i = 1..N (birth order) in the PSO model
    with popularity fading, observed after the last node has arrived:

        r_i = beta * 2 ln(i) + (1 - beta) * 2 ln(N).

    Older nodes (small i) sit closer to the centre and become hubs.
    """
    beta = pso_beta(gamma)
    i = np.arange(1, N + 1, dtype=float)
    return beta * 2.0 * np.log(i) + (1.0 - beta) * 2.0 * np.log(N)


def hyperbolic_distance(r1, r2, dtheta):
    """Exact distance in the hyperbolic plane (curvature -1) between points
    (r1, theta1) and (r2, theta2) with angular separation dtheta in [0, pi]."""
    x = np.cosh(r1) * np.cosh(r2) - np.sinh(r1) * np.sinh(r2) * np.cos(dtheta)
    return np.arccosh(np.maximum(x, 1.0))


def fermi_dirac(d, R: float, T: float):
    """Connection probability p(d) = 1 / (1 + exp((d - R) / (2T)))."""
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp((d - R) / (2.0 * T)))


def expected_mean_degree_hyperbolic(N: int, T: float, gamma: float, R: float,
                                    n_pairs: int = 400_000, seed: int = 0) -> float:
    """Monte Carlo estimate of the expected mean degree for a given R.

    Expected mean degree = (N - 1) * E[p(d_ij)], averaging over uniformly chosen
    node pairs i < j and a uniform angular separation in [0, pi]. A fixed seed
    makes the estimate (and therefore the calibrated R) deterministic.
    """
    rng = np.random.default_rng(seed)
    r = hyperbolic_radii(N, gamma)
    i = rng.integers(0, N, n_pairs)
    j = rng.integers(0, N - 1, n_pairs)
    j = j + (j >= i)                       # uniform j != i
    dtheta = rng.uniform(0.0, np.pi, n_pairs)
    d = hyperbolic_distance(r[i], r[j], dtheta)
    return float((N - 1) * fermi_dirac(d, R, T).mean())


def calibrate_hyperbolic_R(N: int, T: float, k: float, gamma: float, seed: int = 0) -> float:
    """Find R such that the expected mean degree equals k (bisection; the mean
    degree increases monotonically with R)."""
    lo, hi = 0.0, 6.0 * np.log(N) + 40.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if expected_mean_degree_hyperbolic(N, T, gamma, mid, seed=seed) < k:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def hyperbolic_graph(N: int, T: float, k: float, gamma: float, R: float,
                     rng: np.random.Generator) -> tuple[nx.Graph, dict]:
    """One static PSO snapshot.

    Node i (birth order) has radius r_i (``hyperbolic_radii``) and a uniform
    random angle. Every pair is linked independently with probability
    ``fermi_dirac(d_ij, R, T)``. Pass the R returned by ``calibrate_hyperbolic_R``.
    Returns the graph and the node coordinates.
    """
    r = hyperbolic_radii(N, gamma)
    theta = rng.uniform(0.0, 2.0 * np.pi, N)
    iu, ju = np.triu_indices(N, 1)
    dtheta = np.pi - np.abs(np.pi - np.abs(theta[iu] - theta[ju]))
    p = fermi_dirac(hyperbolic_distance(r[iu], r[ju], dtheta), R, T)
    keep = rng.random(len(iu)) < p
    G = nx.Graph()
    G.add_nodes_from(range(N))
    G.add_edges_from(zip(iu[keep].tolist(), ju[keep].tolist()))
    return G, {"r": r, "theta": theta}


# --------------------------------------------------------------------------- Waxman
WAXMAN_L = np.sqrt(2.0)  # largest distance in the unit square


def expected_mean_degree_waxman(N: int, alpha: float, q: float, n_pairs: int = 400_000, seed: int = 0) -> float:
    """(N - 1) * E[q exp(-d / (alpha L))] for two uniform points in the unit square."""
    rng = np.random.default_rng(seed)
    a, b = rng.random((n_pairs, 2)), rng.random((n_pairs, 2))
    d = np.linalg.norm(a - b, axis=1)
    return float((N - 1) * q * np.exp(-d / (alpha * WAXMAN_L)).mean())


def calibrate_waxman_q(N: int, k: float, alpha: float, seed: int = 0) -> float:
    """Prefactor q giving expected mean degree k. The expected degree is linear
    in q, so q = k / (expected degree at q = 1). Raises if q would exceed 1."""
    q = k / expected_mean_degree_waxman(N, alpha, 1.0, seed=seed)
    if q > 1.0:
        raise ValueError(f"alpha={alpha} too small to reach mean degree {k} at N={N}")
    return q


def waxman_graph(N: int, alpha: float, q: float, rng: np.random.Generator) -> tuple[nx.Graph, dict]:
    """Waxman graph: uniform points in the unit square, link probability
    q * exp(-d / (alpha * L)) with L = sqrt(2) (Waxman 1988)."""
    xy = rng.random((N, 2))
    iu, ju = np.triu_indices(N, 1)
    d = np.linalg.norm(xy[iu] - xy[ju], axis=1)
    keep = rng.random(len(iu)) < q * np.exp(-d / (alpha * WAXMAN_L))
    G = nx.Graph()
    G.add_nodes_from(range(N))
    G.add_edges_from(zip(iu[keep].tolist(), ju[keep].tolist()))
    return G, {"xy": xy}


# --------------------------------------------------------------------------- random controls
def er_graph(N: int, n_edges: int, rng: np.random.Generator) -> nx.Graph:
    """Erdos-Renyi G(n, m): exactly n_edges edges placed uniformly at random."""
    return nx.gnm_random_graph(N, n_edges, seed=int(rng.integers(2**31 - 1)))


def degree_preserving(G: nx.Graph, rng: np.random.Generator, swaps_per_edge: int = 10) -> tuple[nx.Graph, bool]:
    """Randomize G by double-edge swaps (Maslov & Sneppen 2002).

    Every node keeps its degree; everything else is randomized. Returns the new
    graph and a flag that is False if networkx stopped before completing all
    requested swaps (possible only for very small or very dense graphs).
    """
    H = G.copy()
    m = H.number_of_edges()
    if m < 2:
        return H, False
    nswap = swaps_per_edge * m
    try:
        nx.double_edge_swap(H, nswap=nswap, max_tries=100 * nswap, seed=int(rng.integers(2**31 - 1)))
        return H, True
    except nx.NetworkXAlgorithmError:
        return H, False

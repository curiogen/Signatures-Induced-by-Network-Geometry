"""Observables on graphs whose values are known exactly."""
import networkx as nx
import numpy as np
import pytest

from netgeom.observables import OBSERVABLES, compute_observables, four_point_delta


def test_complete_graph():
    n = 10
    o = compute_observables(nx.complete_graph(n), seed=0)
    assert o["mean_degree"] == n - 1
    assert o["degree_cv"] == 0
    assert o["max_degree_frac"] == 1
    assert o["transitivity"] == pytest.approx(1)
    assert o["avg_local_clustering"] == pytest.approx(1)
    assert o["mean_edge_jaccard"] == pytest.approx((n - 2) / n)
    assert o["avg_path_length"] == 1
    assert o["mean_core_number"] == n - 1
    assert o["eff_diameter_90"] == pytest.approx(0.9)          # all pairs at distance 1
    assert o["spectral_radius_ratio"] == pytest.approx(1)


def test_cycle():
    o = compute_observables(nx.cycle_graph(12), seed=0)
    assert o["mean_degree"] == 2
    assert o["transitivity"] == 0
    assert o["mean_core_number"] == 2
    assert o["avg_path_length"] == pytest.approx(np.mean([min(d, 12 - d) for d in range(1, 12)]))


def test_largest_component_only():
    G = nx.disjoint_union(nx.complete_graph(8), nx.path_graph(3))
    G.add_nodes_from(range(100, 110))          # isolated nodes
    o = compute_observables(G, seed=0)
    assert o["lcc_fraction"] == pytest.approx(8 / 21)
    assert o["mean_degree"] == 7


def test_four_point_delta_zero_on_tree():
    T = nx.balanced_tree(2, 5)
    dist = np.array(nx.floyd_warshall_numpy(T))
    assert four_point_delta(dist, np.random.default_rng(0)) == pytest.approx(0)


def test_four_point_delta_of_square():
    # 4-cycle: pair sums are 2, 2 and 4, so delta = (4 - 2) / 2 = 1 for the only quadruple
    dist = np.array(nx.floyd_warshall_numpy(nx.cycle_graph(4)))
    assert four_point_delta(dist, np.random.default_rng(0), n_quadruples=50) == pytest.approx(1)


def test_same_seed_same_values():
    G = nx.powerlaw_cluster_graph(500, 3, 0.3, seed=1)
    a, b = compute_observables(G, seed=7), compute_observables(G, seed=7)
    assert all(a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k])) for k in OBSERVABLES)


def test_effective_diameter_interpolates():
    from netgeom.observables import effective_diameter
    d = np.array([1] * 50 + [2] * 30 + [3] * 20)     # cdf: 0.5, 0.8, 1.0
    assert effective_diameter(d) == pytest.approx(2.5)

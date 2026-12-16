"""Checks of the methods: the generators produce what their parameters say, the
observables take their exact values on graphs where these are known, and the
correlation and spectral statistics follow their stated conventions."""
import importlib.util
import sys

import networkx as nx
import numpy as np
import pytest

from netgeom import models as m
from netgeom import spectral as sp
from netgeom.design import ROOT
from netgeom.observables import OBSERVABLES, compute_observables, four_point_delta


# =========================================================================== generators

def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


PSO = _load("pso_n100", "1.0 Generating Networks/1.0.2 Hyperbolic/PSO-N100.py")
WAXMAN = _load("waxman100", "1.0 Generating Networks/1.0.1 Euclidean/Waxman100.py")


def hyperbolic_graph(N, T, k, gamma, R, rng):
    return PSO.PSOInspiredHyperbolicGraph(N, T, k, gamma, R=R).generate(rng)


def waxman_graph(N, alpha, q, rng):
    return WAXMAN.WaxmanGraph(N, None, alpha, q=q).generate(rng)


def test_beta_from_gamma():
    assert m.pso_beta(2.0) == 1.0
    assert m.pso_beta(2.5) == pytest.approx(2 / 3)
    assert m.pso_beta(3.0) == 0.5
    with pytest.raises(ValueError):
        m.pso_beta(1.5)


def test_radii_formula_and_order():
    N, gamma = 100, 2.5
    b = m.pso_beta(gamma)
    r = m.hyperbolic_radii(N, gamma)
    assert r[0] == pytest.approx((1 - b) * 2 * np.log(N))           # first node: ln(1) = 0
    assert r[-1] == pytest.approx(2 * np.log(N))                    # last node sits at 2 ln N
    assert np.all(np.diff(r) > 0)                                   # older nodes are closer to the centre


def test_hyperbolic_distance():
    assert m.hyperbolic_distance(3.0, 3.0, 0.0) == pytest.approx(0.0, abs=1e-6)
    assert m.hyperbolic_distance(2.0, 3.0, np.pi) == pytest.approx(5.0)   # opposite points: through the origin
    assert m.hyperbolic_distance(0.0, 4.0, 1.0) == pytest.approx(4.0)     # from the origin = radius
    assert m.hyperbolic_distance(2.0, 5.0, 0.7) == pytest.approx(m.hyperbolic_distance(5.0, 2.0, 0.7))


def test_fermi_dirac_half_at_R():
    assert m.fermi_dirac(7.0, 7.0, 0.5) == pytest.approx(0.5)
    assert m.fermi_dirac(0.0, 7.0, 0.5) > 0.99
    assert m.fermi_dirac(20.0, 7.0, 0.5) < 1e-5


@pytest.mark.parametrize("N,T,k,gamma", [(100, 0.5, 6, 2.5), (200, 0.3, 4, 2.0), (100, 0.7, 8, 3.0)])
def test_hyperbolic_mean_degree_matches_k(N, T, k, gamma):
    R = m.calibrate_hyperbolic_R(N, T, k, gamma)
    rng = np.random.default_rng(1)
    deg = [2 * hyperbolic_graph(N, T, k, gamma, R, rng)[0].number_of_edges() / N for _ in range(60)]
    assert np.mean(deg) == pytest.approx(k, rel=0.06)


def _mean(f, n=40, seed=2):
    rng = np.random.default_rng(seed)
    return np.mean([f(rng) for _ in range(n)])


def test_gamma_controls_heterogeneity():
    def cv(gamma):
        R = m.calibrate_hyperbolic_R(200, 0.5, 6, gamma)
        return _mean(lambda rng: (lambda d: d.std() / d.mean())(
            np.array([x for _, x in hyperbolic_graph(200, 0.5, 6, gamma, R, rng)[0].degree()])))
    assert cv(2.0) > cv(2.5) > cv(3.0)


def test_temperature_controls_clustering():
    def clust(T):
        R = m.calibrate_hyperbolic_R(200, T, 6, 2.5)
        return _mean(lambda rng: nx.transitivity(hyperbolic_graph(200, T, 6, 2.5, R, rng)[0]))
    assert clust(0.3) > clust(0.5) > clust(0.7)


def test_waxman_mean_degree():
    q = m.calibrate_waxman_q(100, 6, 0.2)
    deg = _mean(lambda rng: 2 * waxman_graph(100, 0.2, q, rng)[0].number_of_edges() / 100, n=60)
    assert deg == pytest.approx(6, rel=0.05)
    with pytest.raises(ValueError):
        m.calibrate_waxman_q(50, 6, 0.05)


def test_er_has_exact_edge_count():
    G = m.er_graph(100, 300, np.random.default_rng(0))
    assert G.number_of_nodes() == 100 and G.number_of_edges() == 300


def test_degree_preserving_keeps_degrees_and_changes_edges():
    G = nx.barabasi_albert_graph(200, 3, seed=1)
    H, complete = m.degree_preserving(G, np.random.default_rng(0), swaps_per_edge=10)
    assert complete
    assert dict(G.degree()) == dict(H.degree())
    shared = len(set(map(frozenset, G.edges())) & set(map(frozenset, H.edges())))
    assert shared < 0.3 * G.number_of_edges()


def test_generators_are_reproducible():
    R = m.calibrate_hyperbolic_R(100, 0.5, 6, 2.5)
    a = hyperbolic_graph(100, 0.5, 6, 2.5, R, np.random.default_rng(5))[0]
    b = hyperbolic_graph(100, 0.5, 6, 2.5, R, np.random.default_rng(5))[0]
    assert sorted(a.edges()) == sorted(b.edges())


# =========================================================================== observables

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


# =========================================================================== correlations and spectra

def _data(M=400, p=6, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(M, 1))
    return np.hstack([z + 0.5 * rng.normal(size=(M, 3)), rng.normal(size=(M, p - 3))])


def test_pearson_matches_numpy():
    X = _data()
    assert np.allclose(sp.pearson(X), np.corrcoef(X, rowvar=False))


def test_eigen_order_sign_and_trace():
    C = sp.pearson(_data())
    vals, vecs = sp.eig_desc(C)
    assert np.all(np.diff(vals) <= 1e-12)
    assert vals.sum() == pytest.approx(C.shape[0])
    assert np.allclose(C @ vecs, vecs * vals)
    for k in range(vecs.shape[1]):
        assert vecs[np.argmax(np.abs(vecs[:, k])), k] > 0


def test_leading_share_extremes():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(300, 1))
    assert sp.leading_share(np.hstack([z, 2 * z + 1, -z])) == pytest.approx(1)
    indep = rng.normal(size=(20000, 5))
    assert sp.leading_share(indep) == pytest.approx(0.2, abs=0.02)


def test_participation_ratio_bounds():
    assert sp.participation_ratio(np.array([5.0, 0, 0, 0, 0])) == pytest.approx(1)
    assert sp.participation_ratio(np.ones(5)) == pytest.approx(5)


def test_permutation_null_is_near_mp_edge():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 15))
    null = sp.permutation_null(X, 200, rng)
    assert null[:, 0].mean() == pytest.approx(sp.marchenko_pastur_edge(15, 200), rel=0.1)


def test_bca_interval_covers_population_value():
    # Population lambda_1/p for an exchangeable block of 3 correlated columns plus 3 independent
    rng = np.random.default_rng(3)
    X = _data(M=200, seed=4)
    big = _data(M=200_000, seed=5)
    truth = sp.leading_share(big)
    est, lo, hi, _ = sp.bca_interval(X, sp.leading_share, 1000, rng)
    assert lo < est < hi
    assert lo < truth < hi


def test_redundancy_groups():
    C = np.eye(4)
    C[0, 1] = C[1, 0] = 0.95
    C[1, 2] = C[2, 1] = -0.92
    groups = sp.redundancy_groups(C, ["a", "b", "c", "d"], 0.9)
    assert groups == [["a", "b", "c"], ["d"]]


def test_abs_cos_sign_free():
    u = np.array([1.0, 2.0, 0.5])
    assert sp.abs_cos(u, -u) == pytest.approx(1)

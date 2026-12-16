"""The generators produce what their parameters say they should."""
import importlib.util
import sys

import networkx as nx
import numpy as np
import pytest

from netgeom import models as m
from netgeom.design import ROOT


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

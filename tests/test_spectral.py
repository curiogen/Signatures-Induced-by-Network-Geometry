"""Correlation and spectral conventions."""
import numpy as np
import pytest

from netgeom import spectral as sp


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

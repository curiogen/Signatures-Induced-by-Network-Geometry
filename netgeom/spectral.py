"""Correlation matrices, their spectra and the statistics built on them.

Conventions
-----------
* X has shape (M, p): M network realizations (rows) by p observables (columns).
* Pearson correlations use the unbiased standard deviation (ddof = 1).
* Eigenvalues are sorted in decreasing order and numbered from 1:
  lambda_1 >= lambda_2 >= ... >= lambda_p. "Mode k" is the k-th eigenpair.
* Eigenvectors have unit length. Since v and -v are equally valid, the sign is
  fixed so that the largest-magnitude component is positive. Comparisons of
  eigenvectors use |cos|, which does not depend on the sign.
* For a correlation matrix trace(C) = p, so lambda_k / p is the fraction of the
  total (standardized) variance carried by mode k.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def usable_columns(df: pd.DataFrame, columns: list[str]) -> tuple[list[str], dict]:
    """Columns that can enter a correlation matrix: no missing values and
    non-zero variance. Returns the kept columns and the reason for each removal."""
    dropped = {}
    kept = []
    for c in columns:
        if df[c].isna().any():
            dropped[c] = "missing values"
        elif not df[c].std(ddof=1) > 1e-12:
            dropped[c] = "constant"
        else:
            kept.append(c)
    return kept, dropped


def pearson(X: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix of the columns of X."""
    X = np.asarray(X, dtype=float)
    Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
    C = Z.T @ Z / (X.shape[0] - 1)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)
    return C


def eig_desc(C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (decreasing) and eigenvectors (columns, sign convention above)."""
    vals, vecs = np.linalg.eigh(C)
    vals, vecs = vals[::-1], vecs[:, ::-1]
    signs = np.sign(vecs[np.argmax(np.abs(vecs), axis=0), np.arange(vecs.shape[1])])
    signs[signs == 0] = 1.0
    return vals, vecs * signs


def participation_ratio(vals: np.ndarray) -> float:
    """(sum lambda)^2 / sum lambda^2: about 1 if one mode dominates, p if all are equal."""
    v = np.clip(vals, 0.0, None)
    return float(v.sum() ** 2 / np.sum(v**2))


def leading_share(X: np.ndarray) -> float:
    """lambda_1 / p, the fraction of variance on the leading mode."""
    vals = np.linalg.eigvalsh(pearson(X))
    return float(vals[-1] / X.shape[1])


def abs_cos(u: np.ndarray, v: np.ndarray) -> float:
    return float(abs(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)))


def marchenko_pastur_edge(p: int, M: int) -> float:
    """Largest eigenvalue expected for p independent observables measured on M
    realizations (Marchenko-Pastur upper edge; an asymptotic guide)."""
    return float((1 + np.sqrt(p / (M - 1))) ** 2)


def summarize(X: np.ndarray) -> dict:
    """Scalar spectral summaries of one ensemble."""
    M, p = X.shape
    vals, _ = eig_desc(pearson(X))
    cum = np.cumsum(np.clip(vals, 0, None)) / p
    return {
        "M": M, "p": p,
        "lambda1_share": vals[0] / p,
        "lambda2_share": vals[1] / p,
        "cumvar_2": cum[1], "cumvar_3": cum[2],
        "participation_ratio": participation_ratio(vals),
        "modes_for_80pct": int(np.searchsorted(cum, 0.8 - 1e-12) + 1),
        "mp_edge_share": marchenko_pastur_edge(p, M) / p,
    }


def bca_interval(X: np.ndarray, statistic, B: int, rng: np.random.Generator, level: float = 0.95):
    """Bias-corrected and accelerated (BCa) bootstrap interval over rows of X.

    Plain percentile intervals of lambda_1/p are shifted upwards because the
    leading eigenvalue of a sample correlation matrix is biased upwards; BCa
    corrects for that bias (Efron & Tibshirani 1993, ch. 14).
    Returns (estimate, low, high, bootstrap values).
    """
    X = np.asarray(X, float)
    M = X.shape[0]
    theta = statistic(X)
    boot = np.array([statistic(X[rng.integers(0, M, M)]) for _ in range(B)])
    boot = boot[np.isfinite(boot)]
    # bias correction: how often the bootstrap falls below the estimate
    z0 = norm.ppf(np.clip(np.mean(boot < theta), 1e-6, 1 - 1e-6))
    # acceleration from the jackknife
    jack = np.array([statistic(np.delete(X, i, axis=0)) for i in range(M)])
    d = jack.mean() - jack
    a = np.sum(d**3) / (6.0 * np.sum(d**2) ** 1.5) if np.any(d) else 0.0
    alphas = []
    for q in ((1 - level) / 2, (1 + level) / 2):
        z = norm.ppf(q)
        alphas.append(norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))))
    lo, hi = np.quantile(boot, alphas)
    return theta, float(lo), float(hi), boot


def permutation_null(X: np.ndarray, B: int, rng: np.random.Generator) -> np.ndarray:
    """Eigenvalues after shuffling every column independently. This removes all
    dependence between observables but keeps each one's distribution, so it
    shows how much spectral concentration finite M produces on its own."""
    X = np.asarray(X, float)
    M = X.shape[0]
    out = np.empty((B, X.shape[1]))
    for b in range(B):
        Xp = np.column_stack([col[rng.permutation(M)] for col in X.T])
        out[b] = eig_desc(pearson(Xp))[0]
    return out


def redundancy_groups(C: np.ndarray, names: list[str], threshold: float) -> list[list[str]]:
    """Groups of observables linked by chains of |r| > threshold (connected
    components of the thresholded correlation graph)."""
    p = len(names)
    parent = list(range(p))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(p):
        for j in range(i + 1, p):
            if abs(C[i, j]) > threshold:
                parent[find(i)] = find(j)
    groups: dict[int, list[str]] = {}
    for i in range(p):
        groups.setdefault(find(i), []).append(names[i])
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))

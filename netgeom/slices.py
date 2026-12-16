"""Helpers for the parameter-slice analysis scripts (1.2 Hyperbolic/N100 and
1.1 Euclidean/N100): which slices exist, where their correlation matrices
are, and the same-parameter baselines that every comparison is judged against.

A slice is one ensemble of a model at fixed parameters. The reference slice
has 1000 realizations; two disjoint 200-realization subsets of it give the
spread expected from sampling alone, with no parameter changed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from netgeom import spectral as sp
from netgeom.design import ROOT, SPECTRA, VALIDATION, ensembles, load_config, observables_path

CFG = load_config()
M = CFG["ensemble_size"]
MODEL_INDEX = {"hyperbolic": 0, "waxman": 1}
ANALYSIS_DIR = {"hyperbolic": ROOT / "1.2 Hyperbolic" / "N100", "waxman": ROOT / "1.1 Euclidean" / "N100"}


def model_slices(model: str) -> list[dict]:
    """All slices of a model, reference first, in design order."""
    return [e for e in ensembles() if e["model"] == model]


def reference(model: str) -> dict:
    return next(e for e in model_slices(model) if e["group"] == "ref")


def slice_label(e: dict) -> str:
    """Folder-style label, e.g. N100_T0.5_k6_gamma2.5."""
    from netgeom.design import slice_name
    return slice_name(e)


def correlation(name: str) -> pd.DataFrame:
    """The slice's correlation matrix (correlation_matrix.csv next to its observables)."""
    return pd.read_csv(observables_path(name).parent / "correlation_matrix.csv", index_col=0)


def observables(name: str, n: int | None = None) -> np.ndarray:
    from netgeom.observables import OBSERVABLES
    return pd.read_csv(observables_path(name))[OBSERVABLES].dropna().to_numpy(float)[:n]


def spectrum(C) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (largest first) and eigenvectors of a correlation matrix.

    A correlation matrix is symmetric and positive semi-definite, so
    numpy.linalg.eigh is stable; no diagonal shift or fallback is needed.
    Eigenvalues near zero mean that some observables are (nearly) linear
    combinations of others: a property of the observable set, not of the
    network geometry.
    """
    return sp.eig_desc(np.asarray(C, dtype=float))


def rms_difference(A, B) -> float:
    """D(A, B) = sqrt(mean over i < j of (A_ij - B_ij)^2)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    iu = np.triu_indices(A.shape[0], 1)
    return float(np.sqrt(np.mean((A[iu] - B[iu]) ** 2)))


def rms_baseline(model: str, repeats: int = 500) -> np.ndarray:
    """D between the correlation matrices of two disjoint M-realization subsets
    of the reference slice (sampling noise alone). Random stream
    default_rng([seed, 5, model index]), independent of all other checks."""
    X = observables(reference(model)["name"])
    rng = np.random.default_rng([CFG["seed"], 5, MODEL_INDEX[model]])
    out = []
    for _ in range(repeats):
        perm = rng.permutation(len(X))
        out.append(rms_difference(sp.pearson(X[perm[:M]]), sp.pearson(X[perm[M:2 * M]])))
    return np.array(out)


def stability_tables(model: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Leading-eigenvector |cos| of each variation vs the reference (from
    stability() in 1.3 Validation/run_validation.py) and the same-parameter baseline values."""
    s = pd.read_csv(VALIDATION / "stability.csv")
    b = pd.read_csv(VALIDATION / "stability_baseline.csv")
    return s[s.model == model].reset_index(drop=True), b[b.model == model]["cos_v1"].to_numpy()


def classify_shift(value: float, baseline: np.ndarray, lower_is_shift: bool = True) -> tuple[float, str]:
    """Share of baseline values beyond `value` and the resulting label:
    < 1 %: clear shift, 1-5 %: marginal, otherwise within sampling noise."""
    frac = float(np.mean(baseline < value) if lower_is_shift else np.mean(baseline > value))
    label = "clear shift" if frac < 0.01 else "marginal" if frac < 0.05 else "within sampling noise"
    return frac, label


def spectra_summary() -> pd.DataFrame:
    """lambda_1/p with bootstrap interval for every ensemble (1.3 Validation/spectral_analysis.py)."""
    return pd.read_csv(SPECTRA / "summary.csv").set_index("ensemble")

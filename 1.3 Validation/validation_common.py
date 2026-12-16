"""Shared pieces of the validation scripts in this folder.

The checks that use random numbers (convergence, stability, model_distance,
empirical_distance) draw from ONE random stream, default_rng([seed, 4]), in
that order. run_validation.py runs them in sequence. When one of them is run
on its own, ``validation_rng_for`` replays the checks before it (without
writing anything), so a script run alone gives exactly the same numbers as the
full run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from netgeom import spectral as sp                                  # noqa: E402
from netgeom.design import SPECTRA, VALIDATION, load_config, observables_path  # noqa: E402
from netgeom.seeds import validation_rng                            # noqa: E402

CFG = load_config()
M = CFG["ensemble_size"]
FMT = "%.6g"
REFERENCES = ["hyperbolic_ref", "waxman_ref", "er_hyperbolic_ref", "dp_hyperbolic_ref",
              "er_waxman_ref", "dp_waxman_ref"]
RNG_ORDER = ["convergence", "stability", "model_distance", "empirical_distance"]


def columns() -> list[str]:
    """The observable set fixed by spectral_analysis.py."""
    return json.load(open(SPECTRA / "observable_set.json"))["observables"]


def matrix(name: str, n: int | None = None) -> np.ndarray:
    """Observable matrix of an ensemble (rows with missing values dropped, then the first n rows)."""
    df = pd.read_csv(observables_path(name))[columns()].dropna()
    return df.to_numpy(float)[:n]


def v1(X: np.ndarray) -> np.ndarray:
    """Leading eigenvector of the correlation matrix of X."""
    return sp.eig_desc(sp.pearson(X))[1][:, 0]


def rms_difference(A: np.ndarray, B: np.ndarray) -> float:
    """Root-mean-square difference of the off-diagonal correlations:
    D = sqrt(mean over i < j of (A_ij - B_ij)^2)."""
    iu = np.triu_indices(A.shape[0], 1)
    return float(np.sqrt(np.mean((A[iu] - B[iu]) ** 2)))


def disjoint_pairs(n_total: int, size: int, repeats: int, rng):
    """Index pairs of two disjoint random subsets of the given size."""
    for _ in range(repeats):
        perm = rng.permutation(n_total)
        yield perm[:size], perm[size:2 * size]


def validation_rng_for(check: str) -> np.random.Generator:
    """The shared validation stream in the state it has when `check` starts in the full run."""
    import importlib
    rng = validation_rng()
    for earlier in RNG_ORDER[: RNG_ORDER.index(check)]:
        print(f"  (replaying {earlier} to position the random stream)", flush=True)
        importlib.import_module(earlier).compute(rng)
    return rng


def save(df: pd.DataFrame, name: str, **kw) -> None:
    VALIDATION.mkdir(parents=True, exist_ok=True)
    df.to_csv(VALIDATION / name, index=False, **({"float_format": FMT} | kw))

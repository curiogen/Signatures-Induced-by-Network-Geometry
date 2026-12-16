# Which observables dominate the leading collective mode?
#
# For every parameter slice of the model, the leading eigenvector v1 of the
# correlation matrix is computed; each observable's |v1| component is averaged
# over the slices. The same is done for the Erdos-Renyi and degree-preserving
# nulls of the same slices.
#
# CHANGE IN VERSION 1: the earlier version drew the same four plots as
# plots.py (the two scripts held the same code). The plots are now made only by
# plots.py; this script produces the ranking table, with the nulls alongside.
# An observable that dominates the leading mode of the model AND of its nulls
# reflects size and degrees, not geometry.
#
# Output: top_observables.csv (in this folder; 1.1 Euclidean/N100 for waxman)
#
# Usage: python top-obs.py            (hyperbolic slices)
#        python top-obs.py waxman     (Waxman slices)

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom import slices   # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "hyperbolic"
OUT_FILE = slices.ANALYSIS_DIR[MODEL] / "top_observables.csv"


def mean_abs_loading(names):
    """Average |v1 component| of each observable over the given ensembles."""
    weights = {}
    for name in names:
        C = slices.correlation(name)
        _, vecs = slices.spectrum(C.values)
        for obs, w in zip(C.index, np.abs(vecs[:, 0])):
            weights.setdefault(obs, []).append(w)
    return pd.Series({k: np.mean(v) for k, v in weights.items()})


names = [e["name"] for e in slices.model_slices(MODEL)]
table = pd.DataFrame({
    "model": mean_abs_loading(names),
    "er_null": mean_abs_loading([f"er_{n}" for n in names]),
    "dp_null": mean_abs_loading([f"dp_{n}" for n in names]),
}).sort_values("model", ascending=False)
table.index.name = "observable"
table.insert(0, "rank", range(1, len(table) + 1))
table.to_csv(OUT_FILE, float_format="%.4f")

print(f"Average |v1| over {len(names)} {MODEL} slices (and their nulls):")
print(table.to_string(float_format=lambda x: f"{x:.3f}"))

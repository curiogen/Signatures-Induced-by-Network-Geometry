# Correlation matrix of the observables across the citation subsamples, and
# the same matrix for the two null models built from those subsamples
# (Erdos-Renyi and degree-preserving; 1.0.3 Null Models).
#
# Version 1: only the 15 shared observables enter (bookkeeping columns such as
# the realization number and the LCC fraction are excluded), the first
# M = 200 subsamples are used, and paths are relative to this folder, so the
# script can be run from anywhere.

import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom.design import load_config, observables_path   # noqa: E402
from netgeom.observables import OBSERVABLES                 # noqa: E402

base = Path(__file__).parent
M = load_config()["ensemble_size"]
outdir = base / "citation_correlations"
outdir.mkdir(exist_ok=True)

for name, fname in [("empirical_citation", "corr_citation.csv"),
                    ("er_empirical_citation", "corr_citation_er_null.csv"),
                    ("dp_empirical_citation", "corr_citation_dp_null.csv")]:
    df = pd.read_csv(observables_path(name))[OBSERVABLES].iloc[:M]
    df = df.dropna(axis=1)

    stds = df.std()
    df = df.loc[:, stds > 1e-12]

    corr = df.corr()
    corr.to_csv(outdir / fname, float_format="%.6g")

print("Saved citation correlation matrices (data, ER null, degree-preserving null)")

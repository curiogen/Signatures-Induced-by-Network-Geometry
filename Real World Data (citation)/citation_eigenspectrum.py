# Eigenvalue spectrum of the citation correlation matrix.
# Version 1: paths relative to this folder; no diagonal shift is added before
# the eigendecomposition (a correlation matrix is symmetric positive
# semi-definite, so eigvalsh is stable without it).

import numpy as np
import pandas as pd
from pathlib import Path

base = Path(__file__).parent

C = pd.read_csv(base / "citation_correlations" / "corr_citation.csv", index_col=0).values
C = 0.5 * (C + C.T)

vals = np.linalg.eigvalsh(C)
vals = np.sort(vals)[::-1]

outdir = base / "citation_cloud"
outdir.mkdir(exist_ok=True)

pd.DataFrame({
    "index": range(1, len(vals) + 1),
    "eigenvalue": vals
}).to_csv(outdir / "eigen_spectrum.csv", index=False)

print("Saved citation eigen spectrum")

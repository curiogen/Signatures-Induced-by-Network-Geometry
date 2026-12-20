# Spectral summary of the citation correlation matrix: eigenvalues,
# cumulative share of the trace and the loadings of the leading mode.
# Version 1: paths relative to this folder; no diagonal shift.
# The bootstrap interval of lambda_1/p and the shuffle null are computed for
# every ensemble in 1.3 Validation/spectral_analysis.py.

import numpy as np
import pandas as pd
from pathlib import Path

base = Path(__file__).parent

corr = pd.read_csv(base / "citation_correlations" / "corr_citation.csv", index_col=0)
labels = corr.index.tolist()
C = 0.5 * (corr.values + corr.values.T)

vals, vecs = np.linalg.eigh(C)
idx = np.argsort(vals)[::-1]
vals = vals[idx]
vecs = vecs[:, idx]

outdir = base / "citation_spectral_analysis"
outdir.mkdir(exist_ok=True)

pd.DataFrame({
    "index": range(1, len(vals) + 1),
    "eigenvalue": vals
}).to_csv(outdir / "eigenvalues.csv", index=False)

pd.DataFrame({
    "index": range(1, len(vals) + 1),
    "cumulative_variance": np.cumsum(vals) / vals.sum()
}).to_csv(outdir / "cumulative_variance.csv", index=False)

pd.DataFrame({
    "observable": labels,
    "abs_loading": np.abs(vecs[:, 0])
}).sort_values("abs_loading", ascending=False)\
 .to_csv(outdir / "leading_mode_loadings.csv", index=False)

print("Citation spectral analysis complete")

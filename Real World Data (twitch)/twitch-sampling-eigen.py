# Eigenvalue spectra of every correlation matrix in correlations/ (data and
# null models). Version 1: paths relative to this folder; no diagonal shift.

import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).parent
CORR_DIR = BASE / "correlations"
OUT_FILE = BASE / "eigen_spectra.csv"

def safe_eigenvalues(C):
    C = 0.5 * (C + C.T)
    vals = np.linalg.eigvalsh(C)
    return np.sort(vals)[::-1]


rows = []

for file in sorted(CORR_DIR.glob("corr_*.csv")):
    df = pd.read_csv(file, index_col=0)
    C = df.values

    eigvals = safe_eigenvalues(C)

    for i, val in enumerate(eigvals):
        rows.append({
            "source": file.stem,
            "index": i + 1,
            "eigenvalue": val
        })

out = pd.DataFrame(rows)
out.to_csv(OUT_FILE, index=False)

print(f"Saved eigen spectra to {OUT_FILE}")

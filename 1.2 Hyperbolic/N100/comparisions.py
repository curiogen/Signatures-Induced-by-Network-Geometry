# -----------------------------------------------------------------------------
# Purpose of this script
# -----------------------------------------------------------------------------
#
# This script compares correlation matrices obtained from different parameter
# slices of the same network model (hyperbolic by default; the same script
# serves the Waxman slices of 1.1 Euclidean/N100: python comparisions.py waxman).
#
# One parameter configuration is chosen as a reference. For every other
# configuration, we compare its observable–observable correlation matrix
# against this reference to understand how correlations change when model
# parameters (N, T, k, gamma) are varied.
#
# The goal here is NOT to find pairwise correlations that remain fixed.
# In fact, individual correlations are expected to change significantly
# under parameter variation.
#
# Instead, this script checks whether these changes are structured
# (i.e., organized around a few collective modes) or completely arbitrary.
#
#
# What this script computes
# -----------------------------------------------------------------------------
#
# For each non-reference parameter slice:
#
# 1. The correlation matrix is loaded and aligned with the reference matrix.
#    Alignment ensures that the same observables appear in the same row and
#    column order before any numerical comparison is performed.
#
# 2. The entrywise difference between the reference correlation matrix and
#    the target matrix is computed and saved. This highlights how individual
#    observable correlations drift as parameters change.
#
# 3. The eigenvalue spectrum of both matrices is computed and saved. The
#    spectrum provides a compact summary of the global structure of
#    correlations, independent of individual entries.
#
# 4. (Version 1) The size of the drift is summarized by one number,
#        D = sqrt(mean over i < j of (C_ref,ij - C_target,ij)^2),
#    and compared with the D between two disjoint 200-realization subsets of
#    the reference slice itself (500 pairs). Some drift is expected from
#    sampling alone; only drift beyond that baseline is caused by the
#    parameter change. Output: comparisions/summary.csv, baseline_rms.csv.
#
#
# Note on the spectral computation (corrected in version 1)
# -----------------------------------------------------------------------------
#
# A correlation matrix is symmetric and positive semi-definite, so
# numpy.linalg.eigh is numerically stable and always converges. The earlier
# version added diagonal jitter and fell back to SVD or to zeros, on the
# assumption that hyperbolic correlation matrices are ill-conditioned because
# of a structural property of the networks. Near-zero eigenvalues only mean
# that some observables are nearly linear combinations of others (for example
# an observable that was constant, or two that measure almost the same thing);
# they are a property of the observable set, not evidence about geometry.
#
#
# How this fits into the overall analysis
# -----------------------------------------------------------------------------
#
# This script is a diagnostic and validation step.
#
# It shows how much the pairwise correlations change across parameter slices,
# relative to sampling noise, and records the spectra that later steps compare.
#
# This script does NOT identify geometric signatures by itself.
# It provides the justification for later steps that focus on
# low-dimensional structure, observable reduction, and signature extraction.
#
# -----------------------------------------------------------------------------

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom import slices   # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "hyperbolic"
OUTPUT_DIR = slices.ANALYSIS_DIR[MODEL] / "comparisions"

REFERENCE = slices.reference(MODEL)
REFERENCE_NAME = slices.slice_label(REFERENCE)          # e.g. N100_T0.5_k6_gamma2.5


def align(df1, df2):
    """
    Align two correlation matrices on their common observable set.
    """
    common = df1.index.intersection(df2.index)
    return df1.loc[common, common], df2.loc[common, common]


def eigvals(df):
    """Eigenvalues of a correlation matrix, largest first."""
    return slices.spectrum(df.values)[0]


def compare(reference_df, target_df, out_dir):
    """
    Compare a target correlation matrix with the reference.
    Saves:
    - Entrywise difference matrix
    - Eigenvalue spectra of both matrices
    Returns D, the RMS of the off-diagonal differences.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    diff = reference_df - target_df
    diff.to_csv(out_dir / "corr_diff.csv", float_format="%.6g")

    np.savetxt(out_dir / "eigvals_ref.txt", eigvals(reference_df))
    np.savetxt(out_dir / "eigvals_target.txt", eigvals(target_df))

    return slices.rms_difference(reference_df.values, target_df.values)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ref_df = slices.correlation(REFERENCE["name"])
    baseline = slices.rms_baseline(MODEL)
    pd.DataFrame({"rms_difference": baseline}).to_csv(OUTPUT_DIR / "baseline_rms.csv", index=False, float_format="%.6g")

    rows = []
    for e in slices.model_slices(MODEL):
        if e["name"] == REFERENCE["name"]:
            continue

        target_df = slices.correlation(e["name"])
        ref_aligned, target_aligned = align(ref_df, target_df)

        comp_name = f"{REFERENCE_NAME}_vs_{slices.slice_label(e)}"
        D = compare(ref_aligned, target_aligned, OUTPUT_DIR / comp_name)
        frac, label = slices.classify_shift(D, baseline, lower_is_shift=False)
        rows.append({"variation": e["group"], "slice": slices.slice_label(e), "rms_difference": D,
                     "max_abs_difference": float(np.abs((ref_aligned - target_aligned).values).max()),
                     "baseline_rms_median": float(np.median(baseline)),
                     "baseline_rms_q99": float(np.quantile(baseline, 0.99)),
                     "fraction_baseline_above": frac, "assessment": label})

    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "summary.csv", index=False, float_format="%.6g")
    print(pd.DataFrame(rows)[["variation", "rms_difference", "baseline_rms_q99", "assessment"]].to_string(index=False))
    print("All comparisons completed successfully.")


if __name__ == "__main__":
    main()

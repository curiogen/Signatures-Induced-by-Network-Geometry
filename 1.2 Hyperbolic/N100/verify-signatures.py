# =============================================================================
# Purpose of this script
# =============================================================================
#
# This script verifies whether a robust *collective* signature exists in a
# family of hyperbolic network ensembles generated under different parameters
# (`python verify-signatures.py waxman` runs the same tests on the Waxman
# slices), and whether that signature is specific to the model.
#
# The goal is NOT to check whether individual correlations between observables
# are invariant. In fact, we expect pairwise correlations to change substantially
# when parameters such as temperature, degree, or power-law exponent vary.
#
# Instead, the script tests whether:
#   (i) correlations reorganize in a structured way,
#   (ii) a dominant low-dimensional collective mode persists,
#   (iii) the same set of observables consistently defines that mode, and
#   (iv) (version 1) random graphs with the same size and degrees -- the
#        Erdos-Renyi and degree-preserving nulls -- do NOT show the same mode.
#
#
# High-level idea
# =============================================================================
#
# Each correlation matrix is treated as a point in "observable space".
# Even if individual entries change, the global organization of correlations
# can remain stable.
#
# This stability is detected through spectral analysis:
#   - eigenvalues describe the strength of collective modes,
#   - eigenvectors describe *which observables* participate in those modes.
#
# A robust signature of the model is therefore defined as:
#   pairwise correlations that change with parameters +
#   a dominant eigenvector that stays within sampling noise +
#   consistent observable participation +
#   a leading mode that the null models do not reproduce.
# Without the last condition the signature may come from network size and
# the degree sequence rather than from geometry.
#
#
# What this script checks
# =============================================================================
#
# Given a reference correlation matrix and multiple parameter slices, the script
# performs five diagnostic tests. CHANGE IN VERSION 1: every test is judged
# against the variation between two ensembles with IDENTICAL parameters (the
# same-parameter baseline), instead of fixed thresholds (0.2, 0.7, 0.85), and
# the expected "signature observables" are no longer fixed in advance.
#
# 1. Pairwise correlation instability
#    --------------------------------
#    D, the RMS change of the correlations against the reference, compared
#    with D between two same-parameter ensembles.
#
# 2. Leading eigenvalue stability
#    -----------------------------
#    lambda_1/p (the share of variance in the leading mode) of each slice,
#    with its bootstrap 95 % interval, and the share expected for
#    independent observables (column-shuffle null).
#
# 3. Leading eigenvector stability
#    ------------------------------
#    Computes cosine similarity between the leading eigenvectors of each slice
#    and the reference slice, and how many same-parameter pairs are less
#    similar. High similarity means the same *direction* in observable space
#    is preserved.
#
# 4. Emergent observables
#    --------------------
#    Aggregates the absolute weights of observables in the leading eigenvector
#    across all slices.
#    Observables that consistently receive high weight define the mode.
#
# 5. Specificity (new in version 1)
#    ------------------------------
#    lambda_1/p of the reference slice against its Erdos-Renyi and
#    degree-preserving nulls, and |cos| between the leading eigenvectors of
#    the model and of each null. A null reproduces the direction if its |cos|
#    with the model is within the same-parameter range (above its 1st percentile).
#
#
# Interpretation of outcomes
# =============================================================================
#
# - Eigenvector stability within the model is necessary but not sufficient.
# - If a null concentrates at least as much variance in its leading mode, or
#   has nearly the same leading eigenvector, the collective mode is not
#   specific to the model, however stable it is.
#
# The script prints a final verdict computed from these tests. The verdict of
# the earlier version ("robust hyperbolic collective signature detected") did
# not include the null models and is superseded; its output is in the Git
# history (commit 728f888).
#
# =============================================================================

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom import slices                        # noqa: E402
from netgeom.design import VALIDATION             # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "hyperbolic"
REFERENCE = slices.reference(MODEL)


def cosine_similarity(a, b):
    return abs(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


ens = slices.model_slices(MODEL)
summ = slices.spectra_summary()
C_ref = slices.correlation(REFERENCE["name"])
labels = C_ref.index.tolist()
_, vecs_ref = slices.spectrum(C_ref.values)
v1_ref = vecs_ref[:, 0]

rms_base = slices.rms_baseline(MODEL)
stab, stab_base = slices.stability_tables(MODEL)

rows = []
weights = {lab: [] for lab in labels}
for e in ens:
    C = slices.correlation(e["name"])
    _, vecs = slices.spectrum(C.values)
    for lab, w in zip(C.index, np.abs(vecs[:, 0])):
        weights[lab].append(w)
    if e["name"] == REFERENCE["name"]:
        continue
    cos = cosine_similarity(v1_ref, vecs[:, 0])
    rows.append({"variation": e["group"], "D": slices.rms_difference(C_ref.values, C.values),
                 "cos_v1": cos, "baseline_below": float(np.mean(stab_base < cos))})
res = pd.DataFrame(rows)

avg_weights = {k: np.mean(v) for k, v in weights.items()}
ranked = sorted(avg_weights.items(), key=lambda x: x[1], reverse=True)

print("\n==================== CLAIM VERIFICATION ({}) ====================\n".format(MODEL))

print("1. Pairwise correlation change (D, RMS over observable pairs):")
q99 = np.quantile(rms_base, 0.99)
drift_labels = [slices.classify_shift(d, rms_base, lower_is_shift=False) for d in res.D]
for (_, r), (frac, label) in zip(res.iterrows(), drift_labels):
    print(f"   {r.variation:<10} D = {r.D:.3f}  ({100 * frac:.1f} % of same-parameter pairs higher: {label})")
print(f"   same-parameter D: median {np.median(rms_base):.3f}, 99th percentile {q99:.3f}")
n_change = sum(label == "clear shift" for _, label in drift_labels)
print()

print("2. Concentration of variance in the leading mode (lambda_1/p, 95 % CI):")
for e in ens:
    s = summ.loc[e["name"]]
    print(f"   {e['group']:<10} {s.lambda1_share:.3f}  [{s.lambda1_share_ci_low:.3f}, {s.lambda1_share_ci_high:.3f}]"
          f"   independent observables: {s.null_lambda1_share_q95:.3f} (95th pct)")
print()

print("3. Leading eigenvector stability:")
for _, r in res.iterrows():
    frac, label = slices.classify_shift(r.cos_v1, stab_base)
    print(f"   {r.variation:<10} |cos| = {r.cos_v1:.3f}  ({100 * frac:.1f} % of same-parameter pairs lower: {label})")
n_shift = sum(slices.classify_shift(c, stab_base)[1] == "clear shift" for c in res.cos_v1)
print()

print("4. Observables of the leading mode (average |v1| over slices):")
for k, v in ranked[:6]:
    print(f"   {k:30s} {v:.4f}")
print()

print("5. Specificity: does a null model reproduce the leading mode?")
ref = REFERENCE["name"]
modes = pd.read_csv(VALIDATION / "mode_similarity.csv")
reproduced = []
for k in ("er", "dp"):
    null = f"{k}_{ref}"
    cos = float(modes.query("ensemble_a == @ref and ensemble_b == @null").cos_v1.iloc[0])
    share_model, share_null = summ.loc[ref, "lambda1_share"], summ.loc[null, "lambda1_share"]
    print(f"   {null:<22} lambda_1/p = {share_null:.3f} (model {share_model:.3f}),  |cos(v1)| = {cos:.3f}")
    # same direction: the null is as close to the model as two same-parameter model ensembles (>= 1st percentile)
    if share_null >= share_model or cos >= np.quantile(stab_base, 0.01):
        reproduced.append(k.upper())
print()

print("==================== FINAL VERDICT ====================\n")
print(f"Correlations change clearly beyond sampling noise (< 1 % of same-parameter pairs higher) in {n_change} of {len(res)} variations; "
      f"the leading mode shifts clearly in {n_shift}.")
if reproduced:
    print(f"The {' and '.join(reproduced)} null(s) reproduce the concentration or direction of the leading mode,")
    print("so it is NOT evidence for a signature specific to this model's geometry.")
else:
    print("Neither null reproduces the leading mode: the collective mode is specific to this model")
    print("(relative to these nulls); whether it is specific to its geometry needs other geometric models.")

# =============================================================================
# Purpose of this script
# =============================================================================
#
# This script analyzes how correlation structures between network observables
# behave across different parameter realizations of the same network model
# (hyperbolic by default; `python plots.py waxman` for the Waxman slices,
# written to 1.1 Euclidean/N100/plots).
#
# The focus here is NOT on individual pairwise correlations being stable.
# In fact, we expect many correlations to change significantly when parameters
# such as N, T, k, or gamma are varied.
#
# Instead, this script checks whether these changes are structured at a
# collective level, by studying the spectrum and dominant modes of the
# correlation matrices.
#
#
# What this script produces
# =============================================================================
#
# For a set of correlation matrices (one per parameter slice), the script
# generates four diagnostic outputs:
#
# 1. Pairwise correlation instability maps
#    - Computes |ΔC| between each parameter slice and a reference slice.
#    - Visualizes how much individual correlations drift.
#    - (Version 1) The title gives D, the RMS drift, and the 99th percentile
#      of D between two same-parameter ensembles, for scale.
#
# 2. Eigenvalue spectra of correlation matrices
#    - Computes the ordered eigenvalue spectrum for each correlation matrix.
#    - Eigenvalues summarize collective correlation structure.
#    - Similar spectral shapes across slices indicate low-dimensional structure.
#
# 3. Stability of the dominant eigenvector
#    - Measures cosine similarity between leading eigenvectors of different
#      parameter slices.
#    - High similarity implies that the same collective mode persists even
#      when individual correlations change.
#    - (Version 1) The band shows the 1st-99th percentile of the same
#      similarity between two ensembles with identical parameters: only
#      values below it indicate that the mode changed.
#
# 4. Signature observables
#    - Aggregates the absolute loadings of observables in the leading eigenvector
#      across all parameter slices.
#    - Observables with consistently high loadings are interpreted as those
#      along which the dominant collective mode is expressed.
#
#
# Numerical note (corrected in version 1)
# =============================================================================
#
# A correlation matrix is symmetric positive semi-definite, so numpy's eigh
# always succeeds; the earlier sanitizing, SVD fallbacks, diagonal
# regularization and skipping of slices are removed. Nothing is skipped.
#
#
# Interpretation (revised in version 1)
# =============================================================================
#
# If pairwise correlations are unstable but:
# - eigenvalue spectra remain similar,
# - the leading eigenvector is stable,
# - and the same observables dominate the leading mode,
#
# then the model exhibits a low-dimensional collective organization.
#
# That alone does not make the dominant observables a geometric signature:
# random graphs with the same size and degree sequence (the Erdos-Renyi and
# degree-preserving nulls) can show the same organization. Whether they do is
# tested in 1.3 Validation (spectral_analysis.py, mode_similarity.py) and
# reported by interpretation.py and verify-signatures.py.
#
# =============================================================================

import sys
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom import slices   # noqa: E402

warnings.filterwarnings("ignore")

MODEL = sys.argv[1] if len(sys.argv) > 1 else "hyperbolic"
OUT_DIR = slices.ANALYSIS_DIR[MODEL] / "plots"

PAIRWISE_DIR = OUT_DIR / "pairwise_instability"
SPECTRA_DIR = OUT_DIR / "eigen_spectra"
EIGVEC_DIR = OUT_DIR / "eigenvector_stability"
SIGNATURE_DIR = OUT_DIR / "signature_observables"

for d in [PAIRWISE_DIR, SPECTRA_DIR, EIGVEC_DIR, SIGNATURE_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def load_corr(name):
    df = slices.correlation(name)
    return df.values.astype(float), df.index.tolist()


ens = slices.model_slices(MODEL)
REF = slices.reference(MODEL)
labels = {e["name"]: slices.slice_label(e) for e in ens}
C_ref, obs_labels = load_corr(REF["name"])
rms_base = slices.rms_baseline(MODEL)

# 1. Pairwise correlation instability maps
for e in ens:
    if e["name"] == REF["name"]:
        continue

    C, _ = load_corr(e["name"])
    delta = np.abs(C_ref - C)

    plt.figure(figsize=(6, 5))
    plt.imshow(delta, cmap="viridis", vmin=0, vmax=1)
    plt.colorbar(label="|Δ correlation|")
    plt.xticks(range(len(obs_labels)), obs_labels, rotation=90, fontsize=6)
    plt.yticks(range(len(obs_labels)), obs_labels, fontsize=6)
    plt.title(f"|ΔC| vs reference: {labels[e['name']]}\n"
              f"D = {slices.rms_difference(C_ref, C):.3f} (same parameters, 99th pct: {np.quantile(rms_base, 0.99):.3f})",
              fontsize=8)
    plt.tight_layout()
    plt.savefig(PAIRWISE_DIR / f"delta_{labels[e['name']]}.png", dpi=150)
    plt.close()

# 2. Eigenvalue spectra
plt.figure(figsize=(7, 4))

for e in ens:
    C, _ = load_corr(e["name"])
    eigvals, _ = slices.spectrum(C)
    plt.plot(range(1, len(eigvals) + 1), eigvals, marker="o", label=labels[e["name"]])

plt.axhline(1.0, color="0.5", lw=0.8, ls=":")
plt.xlabel("Eigenvalue index")
plt.ylabel("Eigenvalue")
plt.title("Correlation spectrum across parameter slices")
plt.legend(fontsize=7)
plt.tight_layout()
plt.savefig(SPECTRA_DIR / "eigen_spectra.png", dpi=150)
plt.close()

# 3. Stability of the dominant eigenvector, against the same-parameter baseline
stab, stab_base = slices.stability_tables(MODEL)
lo, hi = np.quantile(stab_base, [0.01, 0.99])

plt.figure(figsize=(7, 4))
plt.axhspan(lo, hi, color="0.85", label="same parameters (1st-99th pct)")
plt.bar(range(len(stab)), stab["cos_v1"], color="tab:blue")
plt.xticks(range(len(stab)), stab["variation"], rotation=30, ha="right")
plt.ylim(0, 1.02)
plt.ylabel("|cos(v₁, reference v₁)|")
plt.title("Stability of dominant eigenvector")
plt.legend(fontsize=7, loc="lower left")
plt.tight_layout()
plt.savefig(EIGVEC_DIR / "leading_eigenvector_similarity.png", dpi=150)
plt.close()

# 4. Signature observables: average |v1| over slices, model and nulls
weights = {}
for kind, prefix in (("model", ""), ("ER null", "er_"), ("degree-preserving null", "dp_")):
    for e in ens:
        C, labels_obs = load_corr(prefix + e["name"])
        _, vecs = slices.spectrum(C)
        for obs, w in zip(labels_obs, np.abs(vecs[:, 0])):
            weights.setdefault(kind, {}).setdefault(obs, []).append(w)

order = sorted(obs_labels, key=lambda o: -np.mean(weights["model"][o]))
x = np.arange(len(order))
plt.figure(figsize=(9, 4))
for k, (kind, w) in enumerate(weights.items()):
    plt.bar(x + (k - 1) * 0.27, [np.mean(w[o]) for o in order], width=0.27, label=kind)
plt.xticks(x, order, rotation=45, ha="right")
plt.ylabel("Average |v₁ component|")
plt.title("Observables in the leading collective mode")
plt.legend(fontsize=7)
plt.tight_layout()
plt.savefig(SIGNATURE_DIR / "signature_observables.png", dpi=150)
plt.close()

print("All plots generated successfully.")

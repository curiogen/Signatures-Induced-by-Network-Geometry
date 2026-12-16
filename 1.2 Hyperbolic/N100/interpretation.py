# Interpretation of the slice comparisons (run comparisions.py first).
#
# For every parameter variation, two questions:
#   1. Do the pairwise correlations change more than sampling noise allows?
#      (D against the same-parameter baseline, from comparisions.py)
#   2. Does the leading collective mode change?
#      (|cos| between leading eigenvectors against the same-parameter
#       baseline, from stability() in 1.3 Validation/run_validation.py)
#
# CHANGES IN VERSION 1:
# - The fixed thresholds of the earlier version (|Δρ| < 0.15 for "stable",
#   leading-eigenvalue ratio > 0.85 for "preserved") are replaced by
#   comparisons with the variation expected from sampling alone: two
#   ensembles with identical parameters also differ, and a threshold is only
#   meaningful relative to that difference.
# - The global verdict no longer states that "a stable low-dimensional
#   collective structure exists". Whether a stable leading mode says anything
#   about geometry depends on whether random graphs with the same size and
#   degrees show it too; the verdict therefore also reports lambda_1/p of the
#   reference slice next to its Erdos-Renyi and degree-preserving nulls.
#
# Usage: python interpretation.py            (hyperbolic slices)
#        python interpretation.py waxman     (Waxman slices, 1.1 Euclidean)

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom import slices   # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "hyperbolic"
COMPARISONS = slices.ANALYSIS_DIR[MODEL] / "comparisions"


def analyze_all_comparisons():
    summary = pd.read_csv(COMPARISONS / "summary.csv")
    stab, stab_base = slices.stability_tables(MODEL)
    rows = []
    for _, c in summary.iterrows():
        cos = float(stab.loc[stab.variation == c["variation"], "cos_v1"].iloc[0])
        frac, mode_label = slices.classify_shift(cos, stab_base, lower_is_shift=True)
        rows.append({"variation": c["variation"], "slice": c["slice"],
                     "rms_difference": c["rms_difference"], "correlations": c["assessment"],
                     "cos_v1": cos, "fraction_baseline_below": frac, "leading_mode": mode_label})
        print_folder_report(rows[-1], c)
    out = pd.DataFrame(rows)
    out.to_csv(COMPARISONS / "interpretation.csv", index=False, float_format="%.6g")
    print_global_verdict(out)


def print_folder_report(r, c):
    print("\n" + "=" * 80)
    print(f"Comparison: {slices.slice_label(slices.reference(MODEL))} vs {r['slice']}")
    print("=" * 80)

    print("\nCorrelation drift:")
    print(f"  D (RMS |Δρ|)            : {r['rms_difference']:.4f}")
    print(f"  Max |Δρ|                : {c['max_abs_difference']:.4f}")
    print(f"  Same-parameter D, 99th %: {c['baseline_rms_q99']:.4f}")
    print(f"  Status                  : {r['correlations'].upper()}")

    print("\nLeading collective mode:")
    print(f"  |cos(v1, v1_ref)|       : {r['cos_v1']:.4f}")
    print(f"  Baseline pairs below    : {100 * r['fraction_baseline_below']:.1f} %")
    print(f"  Status                  : {r['leading_mode'].upper()}")


def print_global_verdict(results):
    n = len(results)
    drift_clear = int((results.correlations == "clear shift").sum())
    drift_marginal = int((results.correlations == "marginal").sum())
    clear = results.loc[results.leading_mode == "clear shift", "variation"].tolist()
    marginal = results.loc[results.leading_mode == "marginal", "variation"].tolist()

    summ = slices.spectra_summary()
    ref = slices.reference(MODEL)["name"]

    print("\n" + "#" * 80)
    print("GLOBAL SUMMARY")
    print("#" * 80)
    print(f"Pairwise correlations (D): clear change in {drift_clear} of {n} variations, marginal in {drift_marginal}, "
          f"within sampling noise in {n - drift_clear - drift_marginal}.")
    print(f"Leading mode: clear shift in {len(clear)} ({', '.join(clear) or 'none'}), "
          f"marginal in {len(marginal)} ({', '.join(marginal) or 'none'}), "
          f"within sampling noise in {n - len(clear) - len(marginal)}.")
    print("\nIs the concentration of variance specific to this model?")
    for name in (ref, f"er_{ref}", f"dp_{ref}"):
        s = summ.loc[name]
        print(f"  {name:<24} lambda_1/p = {s.lambda1_share:.3f}  "
              f"[{s.lambda1_share_ci_low:.3f}, {s.lambda1_share_ci_high:.3f}]")
    nulls_higher = [k for k in ("er", "dp") if summ.loc[f"{k}_{ref}", "lambda1_share"] >= summ.loc[ref, "lambda1_share"]]
    if nulls_higher:
        print(f"  The {' and '.join(n.upper() for n in nulls_higher)} null(s) concentrate at least as much variance "
              "in the leading mode: the concentration alone is not a signature of this model's geometry.")
    else:
        print("  Both nulls concentrate less variance in the leading mode than the model.")


if __name__ == "__main__":
    analyze_all_comparisons()

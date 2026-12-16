# Eigenmode stability under parameter variation.
#
# This replaces the pairwise-instability and eigenvector-stability numbers of
# 1.2 Hyperbolic/N100 with a test against a baseline. For every parameter
# variation (hyperbolic: N, T, k, gamma; Waxman: N, k, alpha) the leading
# eigenvector is compared with that of the reference slice (|cos|). The same
# comparison between two disjoint 200-realization subsets of the reference
# ensemble (500 pairs) gives the baseline: how different two leading
# eigenvectors are from sampling alone, with no parameter changed.
#
# A variation shifts the leading mode if its |cos| lies in the lower tail of
# the baseline (< 1 % of baseline values below it: clear; 1-5 %: marginal).
#
# Outputs: results/validation/stability.csv, stability_baseline.csv

import pandas as pd

from validation_common import CFG, M, disjoint_pairs, matrix, save, sp, v1, validation_rng_for
from netgeom.design import ensembles


def compute(rng):
    """|cos| of v1 between each variation and its reference, and the
    same-parameter baseline from disjoint reference subsets of size M."""
    rows, base = [], []
    for model in ("hyperbolic", "waxman"):
        ref = matrix(f"{model}_ref")
        ref_v1 = v1(ref[:M])
        for e in ensembles():
            if e["model"] == model and e["group"] != "ref":
                rows.append({"model": model, "variation": e["group"], "cos_v1": sp.abs_cos(v1(matrix(e["name"], M)), ref_v1)})
        for a, b in disjoint_pairs(len(ref), M, 500, rng):
            base.append({"model": model, "cos_v1": sp.abs_cos(v1(ref[a]), v1(ref[b]))})
    return pd.DataFrame(rows), pd.DataFrame(base)


if __name__ == "__main__":
    s, b = compute(validation_rng_for("stability"))
    save(s, "stability.csv")
    save(b, "stability_baseline.csv")
    print("stability done")

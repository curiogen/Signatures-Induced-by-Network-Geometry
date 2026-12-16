# How different are the correlation matrices of two models?
#
# Distance between two correlation matrices A and B (p x p):
#
#     D(A, B) = sqrt( mean over i < j of (A_ij - B_ij)^2 ),
#
# the root-mean-square difference of the off-diagonal correlations.
#
# Between two different models, D is computed from random 200-realization
# subsets of their 1000-realization pools; within one model, from two
# disjoint subsets of its pool. 200 repeats each. Two models are
# distinguishable when the between-model values lie above the within-model
# values; |cos| between the leading eigenvectors is reported alongside.
#
# Output: results/validation/model_distance.csv

import itertools

import pandas as pd

from validation_common import M, REFERENCES, disjoint_pairs, matrix, rms_difference, save, sp, validation_rng_for


def compute(rng):
    """RMS difference of correlation matrices between models (M realizations
    each, random subsets of the 1000-realization pools) versus between two
    disjoint subsets of the same model."""
    pools = {n: matrix(n) for n in REFERENCES}
    rows = []
    for a, b in itertools.combinations_with_replacement(REFERENCES, 2):
        for r in range(200):
            if a == b:
                i, j = next(disjoint_pairs(len(pools[a]), M, 1, rng))
                Xa, Xb = pools[a][i], pools[a][j]
            else:
                Xa = pools[a][rng.choice(len(pools[a]), M, replace=False)]
                Xb = pools[b][rng.choice(len(pools[b]), M, replace=False)]
            Ca, Cb = sp.pearson(Xa), sp.pearson(Xb)
            rows.append({"ensemble_a": a, "ensemble_b": b, "repeat": r, "rms_difference": rms_difference(Ca, Cb),
                         "cos_v1": sp.abs_cos(sp.eig_desc(Ca)[1][:, 0], sp.eig_desc(Cb)[1][:, 0])})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    save(compute(validation_rng_for("model_distance")), "model_distance.csv")
    print("model distance done")

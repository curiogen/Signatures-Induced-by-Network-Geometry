# Can an empirical network be told apart from its own null models?
#
# The 200 subsamples of each dataset are split into two random halves of 100.
# D (see model_distance.py) is computed between the correlation matrices of
# the two halves (baseline: sampling noise alone) and between one half and
# the Erdos-Renyi / degree-preserving randomizations of the other half.
# 200 random splits per dataset.
#
# Output: results/validation/empirical_distance.csv

import pandas as pd

from validation_common import CFG, M, disjoint_pairs, matrix, rms_difference, save, sp, validation_rng_for


def compute(rng):
    rows = []
    for ds in CFG["empirical"]["datasets"]:
        real = matrix(f"empirical_{ds}", M)
        nulls = {k: matrix(f"{k}_empirical_{ds}", M) for k in ("er", "dp")}
        for r in range(200):
            a, b = next(disjoint_pairs(len(real), len(real) // 2, 1, rng))
            Ca = sp.pearson(real[a])
            row = {"dataset": ds, "repeat": r, "real_vs_real": rms_difference(Ca, sp.pearson(real[b]))}
            for k, X in nulls.items():
                row[f"real_vs_{k}"] = rms_difference(Ca, sp.pearson(X[b]))
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    save(compute(validation_rng_for("empirical_distance")), "empirical_distance.csv")
    print("empirical distance done")

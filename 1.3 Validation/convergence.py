# Ensemble-size convergence: how many realizations M are needed before
# lambda_1/p and the leading eigenvector stop changing?
#
# From each 1000-realization reference ensemble (hyperbolic, Waxman and their
# nulls), M = 10 ... 500 realizations are drawn 200 times. For each draw:
# lambda_1/p, the same quantity after shuffling every column independently
# (the value expected without any correlation), and |cos| between the leading
# eigenvector and that of all 1000 realizations.
#
# Small ensembles overstate lambda_1/p: with few realizations, sampling noise
# alone concentrates variance in the leading mode. The original analysis used
# M = 30; this check measures how large that effect is.
#
# Output: results/validation/convergence.csv

import numpy as np
import pandas as pd

from validation_common import CFG, REFERENCES, matrix, save, sp, v1, validation_rng_for


def compute(rng):
    rows = []
    for name in REFERENCES:
        X = matrix(name)
        full = v1(X)
        for m in CFG["convergence"]["M_values"]:
            for r in range(CFG["convergence"]["repeats"]):
                idx = rng.choice(len(X), m, replace=False)
                Xs = X[idx]
                Xn = np.column_stack([c[rng.permutation(m)] for c in Xs.T])   # shuffled columns
                rows.append({"ensemble": name, "M": m, "repeat": r,
                             "lambda1_share": sp.leading_share(Xs),
                             "null_lambda1_share": sp.leading_share(Xn),
                             "cos_v1_to_full": sp.abs_cos(v1(Xs), full)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    save(compute(validation_rng_for("convergence")), "convergence.csv")
    print("convergence done")

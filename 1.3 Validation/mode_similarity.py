# Similarity of the leading collective modes across ensembles.
#
# |cos| between the leading eigenvectors of every pair among: the hyperbolic
# and Waxman references, their Erdos-Renyi and degree-preserving nulls, and the
# three empirical datasets. This replaces the cross-network comparison of the
# earlier global-check.py with one that includes the null models: a real
# network whose leading mode matches the hyperbolic one no better than it
# matches its degree-preserving null gives no evidence for hyperbolic geometry.
#
# Output: results/validation/mode_similarity.csv

import pandas as pd

from validation_common import CFG, M, REFERENCES, matrix, save, sp, v1
from netgeom.design import ensembles


def compute():
    names = REFERENCES + [e["name"] for e in ensembles() if e["group"] in CFG["empirical"]["datasets"]]
    vecs = {n: v1(matrix(n, M)) for n in names}
    return pd.DataFrame([{"ensemble_a": a, "ensemble_b": b, "cos_v1": sp.abs_cos(vecs[a], vecs[b])}
                         for a in names for b in names])


if __name__ == "__main__":
    save(compute(), "mode_similarity.csv")
    print("mode similarity done")

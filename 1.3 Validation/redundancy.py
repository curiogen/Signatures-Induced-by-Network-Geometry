# Redundancy among the observables.
#
# Observables that are nearly the same quantity (|r| > 0.9 in an ensemble)
# inflate lambda_1/p: the leading mode then partly counts the same thing
# several times. Here the observables of each ensemble are grouped by
# |r| > 0.9 (connected components of that graph), each group is represented
# by its first member, and lambda_1/p is recomputed on this reduced set.
#
# Outputs: results/validation/redundancy.csv, redundancy_groups.csv

import pandas as pd

from validation_common import CFG, M, columns, matrix, save, sp
from netgeom.design import ensembles


def compute():
    cols = columns()
    thr = CFG["statistics"]["redundancy_threshold"]
    groups, rows = [], []
    for e in ensembles():
        X = matrix(e["name"], M)
        C = sp.pearson(X)
        g = sp.redundancy_groups(C, cols, thr)
        keep = [cols.index(grp[0]) for grp in g]            # first member (in table order) represents the group
        for i, grp in enumerate(g):
            if len(grp) > 1:
                groups.append({"ensemble": e["name"], "group": i + 1, "observables": "; ".join(grp)})
        rows.append({"ensemble": e["name"], "p": len(cols), "p_reduced": len(keep),
                     "lambda1_share": sp.leading_share(X), "lambda1_share_reduced": sp.leading_share(X[:, keep]),
                     "largest_group": len(g[0])})
    return pd.DataFrame(rows), pd.DataFrame(groups)


if __name__ == "__main__":
    r, g = compute()
    save(r, "redundancy.csv")
    save(g, "redundancy_groups.csv", float_format=None)
    print("redundancy done")

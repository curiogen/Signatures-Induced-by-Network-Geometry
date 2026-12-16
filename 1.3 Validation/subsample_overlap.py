# How much do the empirical subsamples overlap?
#
# The node sets of every subsample are regenerated from their seeds (the same
# random streams as the subsampling scripts) and compared pairwise (Jaccard
# overlap). Also reported: the share of the network that appears in at least
# one subsample. Overlapping subsamples are not independent realizations, so
# this bounds how far the empirical ensembles can be treated like synthetic ones.
#
# Output: results/validation/subsample_overlap.csv

import itertools

import numpy as np
import pandas as pd

from validation_common import ROOT, save
from netgeom.design import ensembles
from netgeom.empirical import bfs_nodes, load_edgelist
from netgeom.seeds import realization_rngs


def compute():
    rows = []
    for e in ensembles():
        if e["model"] != "empirical":
            continue
        G = load_edgelist(ROOT / e["params"]["file"])
        sets = [set(bfs_nodes(G, e["params"]["n"], realization_rngs(e["id"], i)[0])) for i in range(e["M"])]
        jac = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]
        rows.append({"dataset": e["group"], "network_nodes": G.number_of_nodes(), "network_edges": G.number_of_edges(),
                     "subsample_nodes": e["params"]["n"], "M": e["M"],
                     "jaccard_mean": np.mean(jac), "jaccard_median": np.median(jac), "jaccard_max": np.max(jac),
                     "fraction_of_network_covered": len(set().union(*sets)) / G.number_of_nodes()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    save(compute(), "subsample_overlap.csv")
    print("subsample overlap done")

# Erdos-Renyi null model: for every network of a source ensemble, a random
# graph G(n, m) with the same number of nodes n and edges m.
#
# It answers: how much of the correlation structure is produced by size and
# density alone? Correlations that survive in this null say nothing about
# geometry.
#
# Usage: python er_null.py                       all source ensembles
#        python er_null.py hyperbolic_ref        selected source ensembles

import sys

from null_models import run

if __name__ == "__main__":
    run("er", sys.argv[1:])

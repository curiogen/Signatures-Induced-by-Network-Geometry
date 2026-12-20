# Degree-preserving null model: every network of a source ensemble is rewired
# by double-edge swaps (10 per edge, Maslov & Sneppen 2002). Every node keeps
# its degree; clustering, communities and any geometric arrangement of the
# links are randomized.
#
# It answers: how much of the correlation structure is produced by the degree
# sequence alone? A signature that this null reproduces is a degree signature,
# not a geometric one.
#
# Usage: python dp_null.py                       all source ensembles
#        python dp_null.py hyperbolic_ref        selected source ensembles

import sys

from null_models import run

if __name__ == "__main__":
    run("dp", sys.argv[1:])

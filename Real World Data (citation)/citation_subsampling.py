# ================================================================
# Connected subsamples of the citation network
# ================================================================
#
# The observables are compared across ensembles of networks of a few
# thousand nodes, so the 34,401-node citation network is analysed through
# an ensemble of connected subsamples of n = 3000 nodes.
#
# Each subsample is grown by a randomized breadth-first expansion from a
# uniformly random start node in the largest connected component:
# neighbours are visited in random order and nodes are added only through
# existing edges until n nodes are reached. The subsample is the subgraph
# induced by these nodes, so it is connected and has exactly n nodes.
#
# CHANGE IN VERSION 1 (an analytical change, not a refactoring):
# - The earlier version first restricted the network to its 5-core and
#   drew the breadth-first samples from the core. That removes every node of
#   degree < 5 and the links to it, which shifts degree, clustering and path
#   statistics in a way no synthetic ensemble shares. The samples are now
#   drawn from the whole largest component, the same procedure for all three
#   datasets.
# - 200 subsamples instead of 20, the same ensemble size M as the synthetic
#   networks, so that finite-M effects on the spectrum are comparable.
# - Subsample i uses its own random stream (netgeom/design.py) instead of the
#   global np.random.seed(42). Nodes are relabelled 0..n-1 in the order of
#   their original ids, so the result does not depend on set iteration order.
#
# Neighbouring subsamples overlap: subsample_overlap() in 1.3 Validation/run_validation.py
# reports how much.
#
# Output: citation_subsamples/subsamples.npz (not version-controlled;
#         rerun this script to recreate it)
# ================================================================

import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom.design import by_name, networks_path              # noqa: E402
from netgeom.empirical import bfs_subsample, load_edgelist     # noqa: E402
from netgeom.design import realization_rngs                     # noqa: E402
from netgeom.workflow import save_graphs                        # noqa: E402
from netgeom.workflow import record_generation                 # noqa: E402

ENSEMBLE = "empirical_citation"
e = by_name(ENSEMBLE)
N_SUBSAMPLE = e["params"]["n"]          # 3000
N_REALIZATIONS = e["M"]                 # 200

G = load_edgelist(ROOT / e["params"]["file"])

subsamples = []
for i in range(N_REALIZATIONS):
    rng = realization_rngs(e["id"], i)[0]
    subsamples.append(bfs_subsample(G, N_SUBSAMPLE, rng))

out = networks_path(ENSEMBLE)
out.parent.mkdir(exist_ok=True)
save_graphs(out, subsamples)
record_generation(ENSEMBLE, subsamples)

print("Saved", N_REALIZATIONS, "citation subsamples")

# ================================================================
# Controlled subsampling of the email-Enron network
# ================================================================
#
# The email-Enron network is sparse, heavy-tailed, and exhibits a
# pronounced core–periphery structure. Uniform random node sampling
# almost always produces disconnected or weakly connected subgraphs,
# which makes ensemble-based analysis unstable and unreliable.
#
# Each subsample is therefore constructed by a randomized breadth-first
# expansion starting from a uniformly chosen seed node of the largest
# connected component. Nodes are added only through existing edges until
# the target size is reached.
#
#     This guarantees:
#       - exact connectivity of every subsample,
#       - fixed sample size across realizations,
#       - bounded runtime with no rejection loops.
#
# CHANGE IN VERSION 1 (an analytical change, not a refactoring):
# The earlier version first restricted the network to its 5-core and grew
# the samples inside the core. The k-core removes all nodes of degree < 5
# and their links, so the subsamples no longer represent the network:
# degrees, clustering and path lengths are shifted, and in a way that none
# of the synthetic ensembles shares. The breadth-first expansion now runs
# on the whole largest component, the same procedure for all datasets.
# In addition: 200 realizations (the synthetic ensemble size M) instead of
# 20, and one random stream per realization (netgeom/design.py) instead of
# the global seed 42.
#
# Each subsample represents a finite-size realization of the same
# underlying communication network. Neighbouring subsamples can overlap
# (quantified in subsample_overlap() in 1.3 Validation/run_validation.py).
#
# This ensemble is used downstream to compute observable vectors,
# correlation matrices, and spectral decompositions, allowing direct
# comparison with the Twitch and citation data and with the synthetic
# ensembles under a consistent statistical framework.
#
# Output: email_subsamples/subsamples.npz (not version-controlled)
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

ENSEMBLE = "empirical_email"


def generate_subsamples(G, n_nodes, n_realizations, ensemble_id):
    """Connected breadth-first subsamples; realization i uses its own random stream."""
    return [bfs_subsample(G, n_nodes, realization_rngs(ensemble_id, i)[0]) for i in range(n_realizations)]


def main():
    e = by_name(ENSEMBLE)
    N_SUBSAMPLE = e["params"]["n"]          # 3000
    N_REALIZATIONS = e["M"]                 # 200

    G = load_edgelist(ROOT / e["params"]["file"])

    subsamples = generate_subsamples(G, N_SUBSAMPLE, N_REALIZATIONS, e["id"])

    out = networks_path(ENSEMBLE)
    out.parent.mkdir(exist_ok=True)
    save_graphs(out, subsamples)
    record_generation(ENSEMBLE, subsamples)

    print(len(subsamples), "connected realizations saved")


if __name__ == "__main__":
    main()

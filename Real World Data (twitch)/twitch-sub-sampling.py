# Connected subsamples of the Twitch DE friendship network.
#
# Each subsample of n = 3000 nodes is grown by a randomized breadth-first
# expansion from a uniformly random start node of the largest connected
# component; neighbours are visited in random order. The subsample is the
# subgraph induced by the visited nodes, so it is connected and has exactly
# n nodes.
#
# CHANGE IN VERSION 1 (an analytical change, not a refactoring):
# - The earlier version drew 3000 nodes uniformly at random and kept the
#   largest connected component of the induced subgraph if it had at least
#   90 % of the nodes. Uniform node sampling thins every node's neighbourhood
#   (on average a node keeps about 3000/9498 of its links), so the subsamples
#   had much lower degrees and clustering than the network, and their size
#   varied. The citation and email data were instead sampled from a k-core.
#   All three datasets now use the same breadth-first procedure on the whole
#   largest component.
# - 200 realizations (the synthetic ensemble size M) instead of 20, and one
#   random stream per realization (netgeom/design.py) instead of seed 42.
#
# Output: twitch_subsamples/subsamples.npz (not version-controlled)

import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom.design import by_name, networks_path              # noqa: E402
from netgeom.empirical import bfs_subsample, load_edgelist     # noqa: E402
from netgeom.design import realization_rngs                     # noqa: E402
from netgeom.workflow import save_graphs                        # noqa: E402
from netgeom.workflow import record_generation                 # noqa: E402

ENSEMBLE = "empirical_twitch"


def generate_subsamples(G, n_nodes, n_realizations, ensemble_id):
    """Connected breadth-first subsamples; realization i uses its own random stream."""
    return [bfs_subsample(G, n_nodes, realization_rngs(ensemble_id, i)[0]) for i in range(n_realizations)]


def main():
    e = by_name(ENSEMBLE)
    N_SUBSAMPLE = e["params"]["n"]       # target nodes per realization (3000)
    N_REALIZATIONS = e["M"]              # number of realizations (200)

    G = load_edgelist(ROOT / e["params"]["file"])
    subsamples = generate_subsamples(G, N_SUBSAMPLE, N_REALIZATIONS, e["id"])

    out = networks_path(ENSEMBLE)
    out.parent.mkdir(exist_ok=True)
    save_graphs(out, subsamples)
    record_generation(ENSEMBLE, subsamples)

    print(f"Saved {len(subsamples)} subsampled realizations")


if __name__ == "__main__":
    main()

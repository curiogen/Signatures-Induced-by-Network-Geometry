# This script generates ensembles of synthetic networks embedded in flat
# (Euclidean) space with the Waxman model. They are the Euclidean counterpart
# of the hyperbolic ensembles of 1.0.2 Hyperbolic/PSO-N100.py.
#
# Why a Euclidean model is needed:
# - A signature found in hyperbolic networks says something about hyperbolic
#   geometry only if it is absent from networks built on a different geometry.
#   The Waxman model is the simplest spatial network: nodes in a square, links
#   more likely between nearby nodes.
#
# How nodes are placed:
# - N points are placed uniformly at random in the unit square.
#
# How edges are formed (Waxman 1988):
# - Every pair is linked independently with probability
#
#       p(d) = q · exp(−d / (α L)),     L = √2 (the largest distance in the square),
#
#   where d is the Euclidean distance. α sets the distance scale of linking
#   (smaller α = more local links).
# - The prefactor q is calibrated so that the expected mean degree equals the
#   target k (netgeom.models.calibrate_waxman_q).
#
# What the code actually does:
# - Reference slice (N, k, α) = (100, 6, 0.2) with 1000 realizations.
# - The same N and k variations as the hyperbolic slices (N = 50, 200;
#   k = 4, 8), and α = 0.1 and 0.3, each with 200 realizations.
# - The N = 1000 size check (python Waxman100.py waxman_N1000).
#
# What is measured: the same 15 observables as for every other network
# (netgeom/observables.py), on the largest connected component.
#
# Output (one folder per slice, e.g. N100/N100_k6_alpha0.2/):
#   * networks.npz, observables.csv, correlation_matrix.csv
#
# Usage: python Waxman100.py               all Waxman slices
#        python Waxman100.py waxman_k4     selected slices

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import networkx as nx

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom import models                                                   # noqa: E402
from netgeom.design import ensembles, networks_path                         # noqa: E402
from netgeom.design import realization_rngs                                   # noqa: E402
from netgeom.workflow import save_graphs                                      # noqa: E402
from netgeom.workflow import measure_ensemble, record_generation, write_correlation  # noqa: E402


class WaxmanGraph:
    """
    Waxman random geometric graph in the unit square.

    - N uniform points; link probability q · exp(−d / (α L)), L = √2.
    - q is calibrated so that the expected mean degree equals k.
    """

    def __init__(self, N, k, alpha, q=None):
        self.N = N
        self.k = k
        self.alpha = alpha
        self.q = q if q is not None else models.calibrate_waxman_q(N, k, alpha)
        self.positions = None

    def generate(self, rng):
        """
        Generate one realization.

        1. Place N points uniformly in the unit square.
        2. Link every pair (i < j) with probability q · exp(−d_ij / (α L)).
        """
        self.positions = rng.random((self.N, 2))
        iu, ju = np.triu_indices(self.N, 1)
        d_ij = np.linalg.norm(self.positions[iu] - self.positions[ju], axis=1)
        p_ij = self.q * np.exp(-d_ij / (self.alpha * models.WAXMAN_L))
        keep = rng.random(len(iu)) < p_ij

        G = nx.Graph()
        G.add_nodes_from(range(self.N))
        G.add_edges_from(zip(iu[keep].tolist(), ju[keep].tolist()))
        return G, {'xy': self.positions}


def _one_network(args):
    model, ensemble_id, i = args
    G, _ = model.generate(realization_rngs(ensemble_id, i)[0])
    return G


def generate_and_analyze_slice(name, pool):
    """Generate one Waxman slice, store it and compute its observables and correlations."""
    e = next(x for x in ensembles() if x["name"] == name)
    p = e["params"]
    model = WaxmanGraph(p["N"], p["k"], p["alpha"])

    graphs = pool.map(_one_network, [(model, e["id"], i) for i in range(e["M"])], chunksize=8)
    out = networks_path(name)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_graphs(out, graphs)
    record_generation(name, graphs, {"q": model.q})

    measure_ensemble(name, pool)
    write_correlation(name)
    print(f"  Saved to {out.parent.relative_to(ROOT)}")


def main(selected):
    slices = [e["name"] for e in ensembles() if e["model"] == "waxman" and (not selected or e["name"] in selected)]
    print("=" * 60)
    print("Waxman (Euclidean) Network Generation and Analysis")
    print("=" * 60)
    with Pool() as pool:
        for n, name in enumerate(slices, 1):
            print(f"\n[{n}/{len(slices)}] {name}")
            generate_and_analyze_slice(name, pool)
    print("\nAll Waxman slices completed.")


if __name__ == "__main__":
    main(sys.argv[1:])

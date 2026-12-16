# Shared driver of the two null-model scripts (er_null.py, dp_null.py).
#
# For every realization of a source ensemble (hyperbolic, Waxman or an
# empirical subsample) one null network is built from it:
#   er  Erdos-Renyi G(n, m): same number of nodes and edges, nothing else kept
#   dp  degree-preserving randomization: 10 double-edge swaps per edge
#       (Maslov & Sneppen 2002); every node keeps its degree
#
# Null realization i of ensemble e uses the second (er) or third (dp) stream of
# SeedSequence([seed, e.id, i]) (netgeom/design.py).
#
# Output: 1.0.3 Null Models/<er|dp>/<source ensemble>/
#         networks.npz, observables.csv, correlation_matrix.csv

import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom import models                                                   # noqa: E402
from netgeom.design import ensembles, load_config, networks_path            # noqa: E402
from netgeom.design import realization_rngs                                   # noqa: E402
from netgeom.workflow import load_graphs, save_graphs                         # noqa: E402
from netgeom.workflow import measure_ensemble, record_generation, write_correlation  # noqa: E402

CFG = load_config()


def make_null(args):
    kind, ensemble_id, i, G = args
    _, rng_er, rng_dp = realization_rngs(ensemble_id, i)
    if kind == "er":
        return models.er_graph(G.number_of_nodes(), G.number_of_edges(), rng_er), True
    return models.degree_preserving(G, rng_dp, CFG["nulls"]["swaps_per_edge"])


def run(kind, selected):
    """Build the `kind` null ('er' or 'dp') of every source ensemble (or of the selected ones)."""
    todo = [e for e in ensembles() if e["model"] == kind
            and (not selected or e["name"] in selected or e["source"] in selected)]
    with Pool() as pool:
        for e in todo:
            src = networks_path(e["source"])
            if not src.exists():
                raise FileNotFoundError(f"{src} missing: generate {e['source']} first")
            sources = load_graphs(src)
            results = pool.map(make_null, [(kind, e["id"], i, G) for i, G in enumerate(sources)], chunksize=4)
            graphs = [g for g, _ in results]
            out = networks_path(e["name"])
            out.parent.mkdir(parents=True, exist_ok=True)
            save_graphs(out, graphs)
            record_generation(e["name"], graphs, {"incomplete_swaps": int(sum(not ok for _, ok in results))})
            measure_ensemble(e["name"], pool)
            write_correlation(e["name"])

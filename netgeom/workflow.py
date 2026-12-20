"""Steps shared by every generating script.

record_generation    add one row per ensemble to 1.0 Generating Networks/generation_log.csv
measure_ensemble     compute the observables of the stored networks of an ensemble
write_correlation    the slice's observable correlation matrix (correlation_matrix.csv)
save_graphs          store an ensemble of graphs as one compressed .npz file (load_graphs reads it)

Observables are always measured on the networks as stored in networks.npz
(not on the in-memory graphs), so that every result is a function of the saved
networks alone.
"""
from __future__ import annotations

from multiprocessing import Pool
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from netgeom.design import GENERATION_LOG, by_name, load_config, networks_path, observables_path
from netgeom.observables import OBSERVABLES, compute_observables
from netgeom.design import observable_seed

CFG = load_config()


def record_generation(name: str, graphs: list, info: dict | None = None) -> None:
    """One row per ensemble: model parameters, calibrated R or q, realized mean degree.
    The file is sorted and contains no timings, so it is identical between runs."""
    e = by_name(name)
    # round_trip: every script re-reads and rewrites the log, so floats must survive a read/write cycle exactly
    log = (pd.read_csv(GENERATION_LOG, float_precision="round_trip").set_index("ensemble")
           if GENERATION_LOG.exists() else pd.DataFrame())
    deg = np.array([2 * G.number_of_edges() / G.number_of_nodes() for G in graphs])
    row = {"model": e["model"], "M": len(graphs), **{f"param_{k}": v for k, v in e["params"].items() if k != "file"},
           **(info or {}), "realized_mean_degree": deg.mean(), "realized_mean_degree_sd": deg.std(ddof=1)}
    log = pd.concat([log.drop(index=name, errors="ignore"), pd.DataFrame([row], index=[name])])
    log.index.name = "ensemble"
    GENERATION_LOG.parent.mkdir(parents=True, exist_ok=True)
    log.sort_index().to_csv(GENERATION_LOG)
    print(f"{name:<32} M={len(graphs):<5} <k>={deg.mean():6.2f}", flush=True)


def _measure(args):
    G, seed = args
    return compute_observables(G, seed=seed)


def measure_ensemble(name: str, pool: Pool | None = None) -> pd.DataFrame:
    """Observables of every stored network of the ensemble (one row each), written to its observables file."""
    e = by_name(name)
    src = networks_path(name)
    if not src.exists():
        raise FileNotFoundError(f"{src} missing: generate the networks first")
    graphs = load_graphs(src)
    seeds = [observable_seed(e["id"], i) for i in range(len(graphs))]
    jobs = list(zip(graphs, seeds))
    if pool is None:
        with Pool() as p:
            rows = p.map(_measure, jobs, chunksize=max(1, len(graphs) // 40))
    else:
        rows = pool.map(_measure, jobs, chunksize=max(1, len(graphs) // 40))
    df = pd.DataFrame(rows)[["lcc_fraction", *OBSERVABLES]]
    df.insert(0, "realization", range(len(df)))
    out = observables_path(name)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.8g")
    return df


def write_correlation(name: str) -> pd.DataFrame:
    """Pearson correlation matrix of the observables over the first M realizations
    (M = ensemble_size), saved as correlation_matrix.csv next to the observables."""
    df = pd.read_csv(observables_path(name))[OBSERVABLES].iloc[: CFG["ensemble_size"]]
    C = df.corr()
    C.to_csv(observables_path(name).parent / "correlation_matrix.csv", float_format="%.6g")
    return C


# --------------------------------------------------------------------------- storage
# Save and load an ensemble of graphs as one compressed .npz file.
#
# Edges of all realizations are stored in one array; ``offsets[i]:offsets[i+1]``
# selects the edges of realization i. Nodes are 0..n_nodes[i]-1.


def save_graphs(path: Path, graphs: list[nx.Graph], extra: dict | None = None) -> None:
    edges = [np.array(G.edges(), dtype=np.int32).reshape(-1, 2) for G in graphs]
    offsets = np.concatenate([[0], np.cumsum([len(e) for e in edges])])
    np.savez_compressed(path, edges=np.concatenate(edges), offsets=offsets,
                        n_nodes=np.array([G.number_of_nodes() for G in graphs]), **(extra or {}))


def load_graphs(path: Path) -> list[nx.Graph]:
    z = np.load(path)
    graphs = []
    for i, n in enumerate(z["n_nodes"]):
        G = nx.Graph()
        G.add_nodes_from(range(int(n)))
        G.add_edges_from(z["edges"][z["offsets"][i]:z["offsets"][i + 1]].tolist())
        graphs.append(G)
    return graphs

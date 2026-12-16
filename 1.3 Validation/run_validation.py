# Statistical checks of the study, run in this order:
#
#   convergence          how many realizations are needed (ensemble size)
#   stability            does the leading mode shift when one parameter changes?
#   redundancy           near-duplicate observables and their effect on lambda_1/p
#   model_distance       how different are the correlation matrices of two models?
#   empirical_distance   can a real network be told apart from its randomizations?
#   mode_similarity      leading modes of models, nulls and real networks compared
#   subsample_overlap    how much the empirical subsamples overlap
#
# The checks that use random numbers draw from ONE random stream,
# default_rng([seed, 4]), in the order above, so the outputs depend on that
# order. Run after spectral_analysis.py, which fixes the observable set.
#
# Outputs: results/validation/*.csv

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from netgeom import spectral as sp                                          # noqa: E402
from netgeom.design import SPECTRA, VALIDATION, ensembles, load_config, observables_path  # noqa: E402
from netgeom.empirical import bfs_nodes, load_edgelist                      # noqa: E402
from netgeom.design import realization_rngs, validation_rng                  # noqa: E402

CFG = load_config()
M = CFG["ensemble_size"]
FMT = "%.6g"
REFERENCES = ["hyperbolic_ref", "waxman_ref", "er_hyperbolic_ref", "dp_hyperbolic_ref",
              "er_waxman_ref", "dp_waxman_ref"]


# --------------------------------------------------------------------------- helpers

def columns():
    """The observable set fixed by spectral_analysis.py."""
    return json.load(open(SPECTRA / "observable_set.json"))["observables"]


def matrix(name, n=None):
    """Observable matrix of an ensemble (rows with missing values dropped, then the first n rows)."""
    df = pd.read_csv(observables_path(name))[columns()].dropna()
    return df.to_numpy(float)[:n]


def v1(X):
    """Leading eigenvector of the correlation matrix of X."""
    return sp.eig_desc(sp.pearson(X))[1][:, 0]


def rms_difference(A, B):
    """Root-mean-square difference of the off-diagonal correlations:
    D = sqrt(mean over i < j of (A_ij - B_ij)^2)."""
    iu = np.triu_indices(A.shape[0], 1)
    return float(np.sqrt(np.mean((A[iu] - B[iu]) ** 2)))


def disjoint_pairs(n_total, size, repeats, rng):
    """Index pairs of two disjoint random subsets of the given size."""
    for _ in range(repeats):
        perm = rng.permutation(n_total)
        yield perm[:size], perm[size:2 * size]


def save(df, name, **kw):
    VALIDATION.mkdir(parents=True, exist_ok=True)
    df.to_csv(VALIDATION / name, index=False, **({"float_format": FMT} | kw))


# --------------------------------------------------------------------------- checks

def convergence(rng):
    """Ensemble-size convergence.

    From each 1000-realization reference ensemble (hyperbolic, Waxman and their
    nulls), M = 10 ... 500 realizations are drawn 200 times. For each draw:
    lambda_1/p, the same quantity after shuffling every column independently
    (the value expected without any correlation), and |cos| between the leading
    eigenvector and that of all 1000 realizations. Small ensembles overstate
    lambda_1/p, because sampling noise alone concentrates variance in the
    leading mode; the original analysis used M = 30.
    """
    rows = []
    for name in REFERENCES:
        X = matrix(name)
        full = v1(X)
        for m in CFG["convergence"]["M_values"]:
            for r in range(CFG["convergence"]["repeats"]):
                idx = rng.choice(len(X), m, replace=False)
                Xs = X[idx]
                Xn = np.column_stack([c[rng.permutation(m)] for c in Xs.T])   # shuffled columns
                rows.append({"ensemble": name, "M": m, "repeat": r,
                             "lambda1_share": sp.leading_share(Xs),
                             "null_lambda1_share": sp.leading_share(Xn),
                             "cos_v1_to_full": sp.abs_cos(v1(Xs), full)})
    return pd.DataFrame(rows)


def stability(rng):
    """Eigenmode stability under parameter variation.

    For every parameter variation (hyperbolic: N, T, k, gamma; Waxman: N, k,
    alpha) the leading eigenvector is compared with that of the reference slice
    (|cos|). The same comparison between two disjoint 200-realization subsets
    of the reference ensemble (500 pairs) gives the baseline: how different two
    leading eigenvectors are from sampling alone. A variation shifts the leading
    mode if its |cos| lies in the lower tail of the baseline (< 1 % of baseline
    values below it: clear; 1-5 %: marginal).
    """
    rows, base = [], []
    for model in ("hyperbolic", "waxman"):
        ref = matrix(f"{model}_ref")
        ref_v1 = v1(ref[:M])
        for e in ensembles():
            if e["model"] == model and e["group"] != "ref":
                rows.append({"model": model, "variation": e["group"], "cos_v1": sp.abs_cos(v1(matrix(e["name"], M)), ref_v1)})
        for a, b in disjoint_pairs(len(ref), M, 500, rng):
            base.append({"model": model, "cos_v1": sp.abs_cos(v1(ref[a]), v1(ref[b]))})
    return pd.DataFrame(rows), pd.DataFrame(base)


def redundancy():
    """Redundancy among the observables.

    Observables that are nearly the same quantity (|r| > 0.9 in an ensemble)
    inflate lambda_1/p. The observables of each ensemble are grouped by
    |r| > 0.9 (connected components of that graph), each group is represented
    by its first member, and lambda_1/p is recomputed on this reduced set.
    """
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


def model_distance(rng):
    """How different are the correlation matrices of two models?

    D (rms_difference) between two models is computed from random
    200-realization subsets of their 1000-realization pools; within one model,
    from two disjoint subsets of its pool; 200 repeats each. Two models are
    distinguishable when the between-model values lie above the within-model
    values. |cos| between the leading eigenvectors is reported alongside.
    """
    pools = {n: matrix(n) for n in REFERENCES}
    rows = []
    for a, b in itertools.combinations_with_replacement(REFERENCES, 2):
        for r in range(200):
            if a == b:
                i, j = next(disjoint_pairs(len(pools[a]), M, 1, rng))
                Xa, Xb = pools[a][i], pools[a][j]
            else:
                Xa = pools[a][rng.choice(len(pools[a]), M, replace=False)]
                Xb = pools[b][rng.choice(len(pools[b]), M, replace=False)]
            Ca, Cb = sp.pearson(Xa), sp.pearson(Xb)
            rows.append({"ensemble_a": a, "ensemble_b": b, "repeat": r, "rms_difference": rms_difference(Ca, Cb),
                         "cos_v1": sp.abs_cos(sp.eig_desc(Ca)[1][:, 0], sp.eig_desc(Cb)[1][:, 0])})
    return pd.DataFrame(rows)


def empirical_distance(rng):
    """Can an empirical network be told apart from its own null models?

    The 200 subsamples of each dataset are split into two random halves of 100.
    D is computed between the correlation matrices of the two halves (sampling
    noise alone) and between one half and the Erdos-Renyi / degree-preserving
    randomizations of the other half. 200 random splits per dataset.
    """
    rows = []
    for ds in CFG["empirical"]["datasets"]:
        real = matrix(f"empirical_{ds}", M)
        nulls = {k: matrix(f"{k}_empirical_{ds}", M) for k in ("er", "dp")}
        for r in range(200):
            a, b = next(disjoint_pairs(len(real), len(real) // 2, 1, rng))
            Ca = sp.pearson(real[a])
            row = {"dataset": ds, "repeat": r, "real_vs_real": rms_difference(Ca, sp.pearson(real[b]))}
            for k, X in nulls.items():
                row[f"real_vs_{k}"] = rms_difference(Ca, sp.pearson(X[b]))
            rows.append(row)
    return pd.DataFrame(rows)


def mode_similarity():
    """Similarity of the leading collective modes across ensembles.

    |cos| between the leading eigenvectors of every pair among the hyperbolic
    and Waxman references, their Erdos-Renyi and degree-preserving nulls, and
    the three empirical datasets. A real network whose leading mode matches the
    hyperbolic one no better than it matches its degree-preserving null gives no
    evidence for hyperbolic geometry.
    """
    names = REFERENCES + [e["name"] for e in ensembles() if e["group"] in CFG["empirical"]["datasets"]]
    vecs = {n: v1(matrix(n, M)) for n in names}
    return pd.DataFrame([{"ensemble_a": a, "ensemble_b": b, "cos_v1": sp.abs_cos(vecs[a], vecs[b])}
                         for a in names for b in names])


def subsample_overlap():
    """How much do the empirical subsamples overlap?

    The node sets of every subsample are regenerated from their seeds (the same
    random streams as the subsampling scripts) and compared pairwise (Jaccard
    overlap), with the share of the network that appears in at least one
    subsample. Overlapping subsamples are not independent realizations.
    """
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


# --------------------------------------------------------------------------- main

if __name__ == "__main__":
    rng = validation_rng()
    save(convergence(rng), "convergence.csv")
    print("convergence done", flush=True)
    s, b = stability(rng)
    save(s, "stability.csv")
    save(b, "stability_baseline.csv")
    r, g = redundancy()
    save(r, "redundancy.csv")
    save(g, "redundancy_groups.csv", float_format=None)
    save(model_distance(rng), "model_distance.csv")
    save(empirical_distance(rng), "empirical_distance.csv")
    save(mode_similarity(), "mode_similarity.csv")
    save(subsample_overlap(), "subsample_overlap.csv")
    print("validation done")

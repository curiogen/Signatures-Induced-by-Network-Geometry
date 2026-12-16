# Correlation matrices and their spectra for every ensemble of the study.
#
# For each ensemble (M = 200 realizations; the 1000-realization reference
# ensembles contribute their first 200):
#   * Pearson correlation matrix of the observables
#   * eigenvalues (largest first) and the leading three eigenvectors
#   * lambda_1/p, the share of the total variance in the leading mode, with a
#     BCa bootstrap 95 % interval over realizations (2000 resamples)
#   * a column-shuffle null (1000 shuffles): the spectrum expected if the
#     observables were independent, with the same marginal distributions
#
# This replaces the per-folder eigen-spectrum scripts as the source of the
# numbers reported in the study; those scripts remain as quick looks.
#
# The same observable set is used for every ensemble: a column that is
# constant, or missing in more than 5 % of the realizations of any ensemble,
# is removed everywhere (results/spectra/observable_set.json lists it).
#
# Outputs in 1.3 Validation/results/spectra/:
#   summary.csv       one row per ensemble
#   eigenvalues.csv   ensemble, mode, eigenvalue, share, cumulative share, null mean, null 95th percentile
#   eigenvectors.csv  ensemble, mode (1-3), observable, loading
#   correlations.csv  ensemble, observable_a, observable_b, r

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from netgeom import spectral as sp                                  # noqa: E402
from netgeom.design import SPECTRA, ensembles, load_config, observables_path  # noqa: E402
from netgeom.observables import OBSERVABLES                         # noqa: E402
from netgeom.design import spectral_rng                              # noqa: E402

CFG = load_config()

MAX_MISSING = 0.05     # a column missing in more than 5 % of realizations is dropped


def load_matrix(name, columns, M=None):
    """Observable matrix of one ensemble (first M rows); rows with missing values are dropped."""
    df = pd.read_csv(observables_path(name))
    if M is not None:
        df = df.iloc[:M]
    X = df[columns].dropna()
    return X.to_numpy(float), len(df) - len(X)


def common_observables(ens):
    dropped = {}
    for e in ens:
        df = pd.read_csv(observables_path(e["name"])).iloc[: CFG["ensemble_size"]]
        for c in OBSERVABLES:
            miss = df[c].isna().mean()
            if miss > MAX_MISSING:
                dropped.setdefault(c, []).append(f"{e['name']}: {miss:.0%} missing")
            elif not df[c].std(ddof=1) > 1e-12:
                dropped.setdefault(c, []).append(f"{e['name']}: constant")
    return [c for c in OBSERVABLES if c not in dropped], dropped


def main():
    SPECTRA.mkdir(parents=True, exist_ok=True)
    ens = ensembles()
    cols, dropped = common_observables(ens)
    json.dump({"observables": cols, "dropped": dropped}, open(SPECTRA / "observable_set.json", "w"), indent=1)
    print(f"p = {len(cols)} observables; dropped: {list(dropped)}")
    p = len(cols)
    rows, evals, evecs, corrs = [], [], [], []
    for e in ens:
        rng = spectral_rng(e["id"])
        X, n_dropped = load_matrix(e["name"], cols, CFG["ensemble_size"])
        C = sp.pearson(X)
        vals, vecs = sp.eig_desc(C)
        est, lo, hi, _ = sp.bca_interval(X, sp.leading_share, CFG["statistics"]["bootstrap"], rng)
        null = sp.permutation_null(X, CFG["statistics"]["permutations"], rng)
        lcc = pd.read_csv(observables_path(e["name"]))["lcc_fraction"].iloc[: CFG["ensemble_size"]]
        rows.append({"ensemble": e["name"], "model": e["model"], "group": e["group"], "source": e.get("source", ""),
                     **sp.summarize(X), "lambda1_share_ci_low": lo, "lambda1_share_ci_high": hi,
                     "null_lambda1_share_mean": null[:, 0].mean() / p,
                     "null_lambda1_share_q95": np.quantile(null[:, 0], 0.95) / p,
                     "rows_dropped_missing": n_dropped, "lcc_fraction_mean": lcc.mean()})
        cum = np.cumsum(np.clip(vals, 0, None)) / p
        for k in range(p):
            evals.append({"ensemble": e["name"], "mode": k + 1, "eigenvalue": vals[k], "share": vals[k] / p,
                          "cumulative_share": cum[k], "null_mean": null[:, k].mean(),
                          "null_q95": np.quantile(null[:, k], 0.95)})
        for k in range(3):
            for j, c in enumerate(cols):
                evecs.append({"ensemble": e["name"], "mode": k + 1, "observable": c, "loading": vecs[j, k]})
        for a in range(p):
            for b in range(p):
                corrs.append({"ensemble": e["name"], "observable_a": cols[a], "observable_b": cols[b], "r": C[a, b]})
        print(f"{e['name']:<32} lambda1/p = {est:.3f} [{lo:.3f}, {hi:.3f}]  null {null[:, 0].mean() / p:.3f}", flush=True)
    fmt = "%.6g"
    pd.DataFrame(rows).to_csv(SPECTRA / "summary.csv", index=False, float_format=fmt)
    pd.DataFrame(evals).to_csv(SPECTRA / "eigenvalues.csv", index=False, float_format=fmt)
    pd.DataFrame(evecs).to_csv(SPECTRA / "eigenvectors.csv", index=False, float_format=fmt)
    pd.DataFrame(corrs).to_csv(SPECTRA / "correlations.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()

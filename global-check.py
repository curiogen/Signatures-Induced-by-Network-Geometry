# =============================================================================
# Cross-network comparison of the spectral structure
# =============================================================================
#
# This analysis compares the correlation structure of observables across the
# three real-world networks, and against the synthetic models and the null
# models, using a spectral (eigenvalue) perspective. Each network is
# represented as a "cloud" of subsamples in observable space, where the
# correlation matrix captures how the observables co-vary across realizations.
#
# The leading eigenvalue and its associated eigenvector describe the dominant
# collective direction of this cloud. A larger leading eigenvalue share
# lambda_1/p indicates that most observables align along a single direction,
# meaning the cloud is elongated and effectively low-dimensional rather than
# isotropic. Complementary measures: the number of eigenmodes needed for 80 %
# of the variance, and the spectral gap lambda_1 - lambda_2.
#
# CHANGES IN VERSION 1
# --------------------
# - Bug fix: the leading eigenvector was taken as vecs[:, 0] of numpy's eigh,
#   whose eigenvalues are in ASCENDING order, i.e. the eigenvector of the
#   smallest eigenvalue. The observable-group weights therefore described the
#   least important direction. The leading eigenvector is now the one of the
#   largest eigenvalue.
# - Bug fix: the Twitch matrix was read from twitch_correlations/, which the
#   Twitch scripts never write (they write correlations/), so Twitch was
#   silently left out. Paths are now relative to this file.
# - Each network is compared with its own Erdos-Renyi and degree-preserving
#   nulls and with the synthetic reference models, and lambda_1/p is given with
#   its bootstrap 95 % interval. A difference between two networks is only
#   informative if it exceeds these intervals, and a "geometric regime" can
#   only be read from the spectrum if the nulls do not reproduce it.
# - The earlier interpretation (citation more low-dimensional than email,
#   explained by citation chains and social triadic closure) was written
#   before these controls and is not assumed here; the conclusions printed
#   below are computed from the results.
# =============================================================================

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from netgeom import slices                  # noqa: E402
from netgeom.design import VALIDATION       # noqa: E402

CORR_FILES = {
    "email": ROOT / "Real World Data (email-Enron)" / "email_correlations" / "corr_email.csv",
    "citation": ROOT / "Real World Data (citation)" / "citation_correlations" / "corr_citation.csv",
    "twitch": ROOT / "Real World Data (twitch)" / "correlations" / "corr_twitch.csv",
}


def load_corr(path):
    df = pd.read_csv(path, index_col=0)
    return df.values, df.index.tolist()


def spectrum_metrics(C):
    vals, vecs = slices.spectrum(C)          # largest eigenvalue first
    cum = np.cumsum(vals) / np.sum(vals)

    return {
        "lambda1": vals[0],
        "lambda1_ratio": vals[0] / np.sum(vals),
        "modes_80pct": int(np.searchsorted(cum, 0.8) + 1),
        "spectral_gap": vals[0] - vals[1] if len(vals) > 1 else np.nan,
        "eigenvalues": vals,
        "v1": vecs[:, 0],                    # eigenvector of the largest eigenvalue
    }


def observable_groups(labels, v1):
    groups = {
        "clustering": [],
        "path_core": [],
        "other": [],
    }

    for name, w in zip(labels, np.abs(v1)):
        lname = name.lower()
        if "clustering" in lname or "transitivity" in lname or "jaccard" in lname:
            groups["clustering"].append(w)
        elif "path" in lname or "core" in lname or "diameter" in lname:
            groups["path_core"].append(w)
        else:
            groups["other"].append(w)

    return {k: np.mean(v) if v else 0.0 for k, v in groups.items()}


summ = slices.spectra_summary()
modes = pd.read_csv(VALIDATION / "mode_similarity.csv").set_index(["ensemble_a", "ensemble_b"])["cos_v1"]

rows = []
for name, path in CORR_FILES.items():
    C, labels = load_corr(path)
    spec = spectrum_metrics(C)
    groups = observable_groups(labels, spec["v1"])
    ens = f"empirical_{name}"
    s = summ.loc[ens]

    rows.append({
        "network": name,
        "lambda1_ratio": spec["lambda1_ratio"],
        "lambda1_ci_low": s.lambda1_share_ci_low,
        "lambda1_ci_high": s.lambda1_share_ci_high,
        "er_null_lambda1_ratio": summ.loc[f"er_{ens}", "lambda1_share"],
        "dp_null_lambda1_ratio": summ.loc[f"dp_{ens}", "lambda1_share"],
        "modes_for_80pct": spec["modes_80pct"],
        "spectral_gap": spec["spectral_gap"],
        "clustering_weight": groups["clustering"],
        "path_core_weight": groups["path_core"],
        "cos_v1_dp_null": modes[(ens, f"dp_{ens}")],
        "cos_v1_hyperbolic": modes[(ens, "hyperbolic_ref")],
        "cos_v1_waxman": modes[(ens, "waxman_ref")],
    })

df = pd.DataFrame(rows).set_index("network")
df.to_csv(ROOT / "cross_network_structure_summary.csv", float_format="%.4f")

pd.set_option("display.width", 160)
print("\n===== CROSS-NETWORK STRUCTURE CHECK =====\n")
print(df.round(3).T)

print("\nREADING THE TABLE:")
for name, r in df.iterrows():
    above = r.lambda1_ci_low > max(r.er_null_lambda1_ratio, r.dp_null_lambda1_ratio)
    print(f"- {name}: lambda_1/p = {r.lambda1_ratio:.2f} [{r.lambda1_ci_low:.2f}, {r.lambda1_ci_high:.2f}], "
          f"{'above' if above else 'not above'} both nulls "
          f"(ER {r.er_null_lambda1_ratio:.2f}, DP {r.dp_null_lambda1_ratio:.2f}); "
          f"leading mode |cos| with its degree-preserving null {r.cos_v1_dp_null:.2f}, "
          f"with hyperbolic {r.cos_v1_hyperbolic:.2f}, with Waxman {r.cos_v1_waxman:.2f}.")
print("- Two networks differ in lambda_1/p only if their intervals do not overlap.")
print("- A leading mode close to the degree-preserving null's reflects the degree sequence, not geometry.")

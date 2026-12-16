# Every number quoted in the article and in the README, computed from the
# saved results of this folder and of the observable tables.
#
# Output: 1.3 Validation/results/summary_numbers.yml (a flat list of named,
#         formatted values; the article reads it as its Quarto _variables.yml)
#         and the "Main findings" block of README.md (from docs/readme_findings.md).
#
# Run after spectral_analysis.py and run_validation.py; it recomputes nothing.

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
import pandas as pd

from netgeom.design import GENERATION_LOG, SPECTRA, VALIDATION, load_config, observables_path  # noqa: E402

CFG = load_config()


def f3(x):
    return f"{x:.3f}"


def summary_numbers(summary: pd.DataFrame) -> dict:
    """Every number quoted in the article and the README, computed from the saved results."""
    S = summary.set_index("ensemble")
    v = {}

    def share(name, key):
        r = S.loc[name]
        v[key] = f3(r.lambda1_share)
        v[key + "_ci"] = f"{r.lambda1_share_ci_low:.3f}–{r.lambda1_share_ci_high:.3f}"

    for name, key in [("hyperbolic_ref", "hyp"), ("waxman_ref", "wax"), ("er_hyperbolic_ref", "er_hyp"),
                      ("dp_hyperbolic_ref", "dp_hyp"), ("er_waxman_ref", "er_wax"), ("dp_waxman_ref", "dp_wax")]:
        share(name, key)
        v[key + "_pr"] = f"{S.loc[name, 'participation_ratio']:.1f}"
    for d in CFG["empirical"]["datasets"]:
        for pre, key in (("", d), ("er_", f"er_{d}"), ("dp_", f"dp_{d}")):
            share(f"{pre}empirical_{d}", key)
        v[f"{d}_pr"] = f"{S.loc[f'empirical_{d}', 'participation_ratio']:.1f}"
    for m in ("hyperbolic", "waxman"):
        x = S[S.model == m].lambda1_share
        v[f"{m}_range"] = f"{x.min():.2f}–{x.max():.2f}"
    nulls = S[S.model.isin(["er", "dp"]) & S.source.str.startswith(("hyperbolic", "waxman"))].lambda1_share
    v["synthetic_null_range"] = f"{nulls.min():.2f}–{nulls.max():.2f}"
    v["shuffle_q95"] = f"{S.null_lambda1_share_q95.max():.2f}"
    v["p"] = str(int(S.p.iloc[0]))
    v["M"] = str(int(S.M.iloc[0]))
    v["mp_share"] = f"{S.mp_edge_share.iloc[0]:.2f}"
    v["independent_share"] = f"{1 / S.p.iloc[0]:.3f}"
    emp = S[S.model == "empirical"].lambda1_share
    v["emp_range"] = f"{emp.min():.2f}–{emp.max():.2f}"

    conv = pd.read_csv(VALIDATION / "convergence.csv").groupby(["ensemble", "M"])
    med = conv.lambda1_share.median()
    for m in (10, 30, 200, 500):
        v[f"hyp_M{m}"] = f3(med.loc[("hyperbolic_ref", m)])
    v["hyp_inflation_M30"] = f"{100 * (med.loc[('hyperbolic_ref', 30)] / med.loc[('hyperbolic_ref', 500)] - 1):.0f}"
    q05 = conv.cos_v1_to_full.quantile(0.05)
    v["hyp_cos_M30_q05"] = f"{q05.loc[('hyperbolic_ref', 30)]:.2f}"
    v["hyp_cos_M200_q05"] = f"{q05.loc[('hyperbolic_ref', 200)]:.2f}"
    v["null_M30"] = f3(conv.null_lambda1_share.median().loc[("hyperbolic_ref", 30)])

    stab = pd.read_csv(VALIDATION / "stability.csv")
    base = pd.read_csv(VALIDATION / "stability_baseline.csv").groupby("model").cos_v1
    for m in ("hyperbolic", "waxman"):
        q = base.quantile(0.05).loc[m]
        v[f"{m}_base_median"] = f"{base.median().loc[m]:.2f}"
        v[f"{m}_base_q05"] = f"{q:.2f}"
        x = stab[stab.model == m].copy()
        b = base.get_group(m).to_numpy()
        x["frac_below"] = [(b < c).mean() for c in x.cos_v1]
        v[f"{m}_base_q05_3"] = f"{q:.3f}"
        fmt = lambda d: ", ".join(f"{GROUP_LABEL.get(g, g)} ({c:.3f}; {100 * f:.1f} %)"
                                  for g, c, f in zip(d.variation, d.cos_v1, d.frac_below)) or "none"
        v[f"{m}_clear"] = fmt(x[x.frac_below < 0.01])
        v[f"{m}_marginal"] = fmt(x[(x.frac_below >= 0.01) & (x.frac_below < 0.05)])
        v[f"{m}_clear_names"] = ", ".join(GROUP_LABEL.get(g, g) for g in x[x.frac_below < 0.01].variation) or "none"
        v[f"{m}_marginal_names"] = ", ".join(GROUP_LABEL.get(g, g) for g in x[(x.frac_below >= 0.01) & (x.frac_below < 0.05)].variation) or "none"
        v[f"{m}_n_clear"] = str(int((x.frac_below < 0.01).sum()))
        v[f"{m}_n_marginal"] = str(int(((x.frac_below >= 0.01) & (x.frac_below < 0.05)).sum()))
        v[f"{m}_n_var"] = str(len(x))
        v[f"{m}_cos_range"] = f"{x.cos_v1.min():.2f}–{x.cos_v1.max():.2f}"

    mdr = pd.read_csv(VALIDATION / "model_distance.csv")
    mg = mdr.groupby(["ensemble_a", "ensemble_b"]).rms_difference
    for (a, b), key in [(("hyperbolic_ref", "hyperbolic_ref"), "hyp_self"), (("hyperbolic_ref", "er_hyperbolic_ref"), "hyp_er"),
                        (("hyperbolic_ref", "dp_hyperbolic_ref"), "hyp_dp"), (("waxman_ref", "waxman_ref"), "wax_self"),
                        (("waxman_ref", "er_waxman_ref"), "wax_er"), (("waxman_ref", "dp_waxman_ref"), "wax_dp")]:
        x = mg.get_group((a, b))
        v[f"dmin_{key}"], v[f"dmax_{key}"] = f"{x.min():.3f}", f"{x.max():.3f}"
        v[f"dq05_{key}"], v[f"dq95_{key}"] = f"{x.quantile(0.05):.3f}", f"{x.quantile(0.95):.3f}"
    v["n_pairs"] = str(int(mg.size().iloc[0]))
    sep = min(float(v["dmin_hyp_er"]), float(v["dmin_hyp_dp"])) > float(v["dmax_hyp_self"])
    v["hyp_separation"] = (f"in all {v['n_pairs']} resampled pairs the smallest difference from a randomized version "
                           f"({min(float(v['dmin_hyp_er']), float(v['dmin_hyp_dp'])):.3f}) exceeded the largest difference "
                           f"between two hyperbolic ensembles ({v['dmax_hyp_self']})") if sep else \
                          "the resampled distributions overlap partly"
    md = mdr.groupby(["ensemble_a", "ensemble_b"])[["rms_difference", "cos_v1"]].mean()

    def pair(a, b, col):
        return md.loc[(a, b), col] if (a, b) in md.index else md.loc[(b, a), col]

    for a, b, key in [("hyperbolic_ref", "hyperbolic_ref", "d_hyp_self"), ("hyperbolic_ref", "er_hyperbolic_ref", "d_hyp_er"),
                      ("hyperbolic_ref", "dp_hyperbolic_ref", "d_hyp_dp"), ("hyperbolic_ref", "waxman_ref", "d_hyp_wax"),
                      ("waxman_ref", "waxman_ref", "d_wax_self"), ("waxman_ref", "er_waxman_ref", "d_wax_er"),
                      ("waxman_ref", "dp_waxman_ref", "d_wax_dp")]:
        v[key] = f"{pair(a, b, 'rms_difference'):.2f}"
        v[key.replace("d_", "c_")] = f"{pair(a, b, 'cos_v1'):.2f}"

    ed = pd.read_csv(VALIDATION / "empirical_distance.csv").groupby("dataset").median()
    for d in CFG["empirical"]["datasets"]:
        for c in ("real_vs_real", "real_vs_er", "real_vs_dp"):
            v[f"ed_{d}_{c.split('_')[-1]}"] = f"{ed.loc[d, c]:.2f}"

    ms = pd.read_csv(VALIDATION / "mode_similarity.csv").set_index(["ensemble_a", "ensemble_b"]).cos_v1
    syn = ["hyperbolic_ref", "waxman_ref"]
    emp_names = [f"empirical_{d}" for d in CFG["empirical"]["datasets"]]
    x = [ms.loc[(a, b)] for a in emp_names for b in syn]
    v["cos_emp_syn_range"] = f"{min(x):.2f}–{max(x):.2f}"
    x = [ms.loc[(a, b)] for a in emp_names for b in emp_names if a < b]
    v["cos_emp_emp_range"] = f"{min(x):.2f}–{max(x):.2f}"
    x = [ms.loc[(f"empirical_{d}", f"{k}_empirical_{d}")] for d in CFG["empirical"]["datasets"] for k in ("er", "dp")]
    v["cos_emp_null_range"] = f"{min(x):.2f}–{max(x):.2f}"

    for d in CFG["empirical"]["datasets"]:
        for k in ("er", "dp"):
            v[f"cos_{d}_{k}"] = f"{ms.loc[(f'empirical_{d}', f'{k}_empirical_{d}')]:.2f}"
        for m in ("hyperbolic_ref", "waxman_ref"):
            a, b = sorted([f"empirical_{d}", m])
            v[f"cos_{d}_{m.split('_')[0]}"] = f"{ms.loc[(a, b)] if (a, b) in ms.index else ms.loc[(b, a)]:.2f}"
    a, b = sorted(["empirical_email", "empirical_twitch"])
    v["cos_email_twitch"] = f"{ms.loc[(a, b)]:.2f}"
    geo = S[S.model.isin(["hyperbolic", "waxman"])].index
    v["n_config"] = str(len(geo))
    v["n_er_ge"] = str(sum(S.loc[f"er_{e}", "lambda1_share"] >= S.loc[e, "lambda1_share"] for e in geo))
    v["n_null_ge"] = str(sum(max(S.loc[f"er_{e}", "lambda1_share"], S.loc[f"dp_{e}", "lambda1_share"]) >= S.loc[e, "lambda1_share"] for e in geo))

    red = pd.read_csv(VALIDATION / "redundancy.csv").set_index("ensemble")
    for n, key in [("hyperbolic_ref", "hyp"), ("waxman_ref", "wax"), ("empirical_twitch", "twitch"),
                   ("empirical_email", "email"), ("empirical_citation", "citation")]:
        v[f"red_{key}_p"] = str(int(red.loc[n, "p_reduced"]))
        v[f"red_{key}_l1"] = f3(red.loc[n, "lambda1_share_reduced"])

    ov = pd.read_csv(VALIDATION / "subsample_overlap.csv").set_index("dataset")
    for d in CFG["empirical"]["datasets"]:
        v[f"overlap_{d}"] = f"{ov.loc[d, 'jaccard_mean']:.2f}"

    obs = {n: pd.read_csv(observables_path(n)).iloc[: CFG["ensemble_size"]]
           for n in ["hyperbolic_ref", "waxman_ref", "er_hyperbolic_ref", "dp_hyperbolic_ref"]}
    for n, key in [("hyperbolic_ref", "hyp"), ("waxman_ref", "wax"), ("er_hyperbolic_ref", "er"), ("dp_hyperbolic_ref", "dp")]:
        v[f"trans_{key}"] = f"{obs[n].transitivity.median():.2f}"
        v[f"delta_{key}"] = f"{obs[n].four_point_delta.median():.2f}"
        v[f"cv_{key}"] = f"{obs[n].degree_cv.median():.2f}"

    gen = pd.read_csv(GENERATION_LOG)
    v["incomplete_swaps"] = str(int(gen.incomplete_swaps.fillna(0).sum()))

    return v


def write_readme_summary(v: dict) -> None:
    """Fill the block between the findings markers in README.md from docs/readme_findings.md."""
    readme = ROOT / "README.md"
    text = readme.read_text()
    start, end = "<!-- findings:start (generated by 1.3 Validation/summary_numbers.py) -->", "<!-- findings:end -->"
    if start not in text:
        return
    body = (ROOT / "docs" / "readme_findings.md").read_text().format(**v).strip()
    head, rest = text.split(start, 1)
    readme.write_text(head + start + "\n" + body + "\n" + end + rest.split(end, 1)[1])


GROUP_LABEL = {"N50": "N = 50", "N200": "N = 200", "N1000": "N = 1000", "T0.3": "T = 0.3", "T0.7": "T = 0.7",
               "k4": "k = 4", "k8": "k = 8", "gamma2.0": "γ = 2.0", "gamma3.0": "γ = 3.0",
               "alpha0.1": "α = 0.1", "alpha0.3": "α = 0.3"}


if __name__ == "__main__":
    numbers = summary_numbers(pd.read_csv(SPECTRA / "summary.csv"))
    (VALIDATION.parent / "summary_numbers.yml").write_text(
        "# Generated by 1.3 Validation/summary_numbers.py from the saved results. Do not edit.\n"
        + yaml.safe_dump(numbers, sort_keys=True, allow_unicode=True))
    write_readme_summary(numbers)
    print(f"{len(numbers)} numbers -> 1.3 Validation/results/summary_numbers.yml")

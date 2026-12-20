"""Every figure panel of the article, defined once.

A panel is a pair of functions:
  data_<id>()                    -> pandas.DataFrame   (saved as 2.0 Figures/source_data/<id>.csv)
  draw_<id>(fig, spec, df, letter)                      (draws into a GridSpec cell)

make_individual.py draws each panel on its own; assembly/assemble_figures.py
places several panels in one multi-panel figure. Both call the same functions,
so individual and assembled figures cannot drift apart.
Panels read only the saved results (observable tables next to each ensemble,
1.3 Validation/results/; no network is regenerated,
except the three example drawings, which are regenerated from their seeds and
checked against the stored edges).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from style import COLORS, DIVERGING, INK, INK2, MARKERS, NAMES, ROOT, RULE, letter_at, title

sys.path.insert(0, str(ROOT))
from netgeom import models  # noqa: E402
import importlib.util  # noqa: E402


def _generator_module(relpath: str, name: str):
    """The network generators are the classes in 1.0 Generating Networks (file names with spaces and hyphens)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_PSO = _generator_module("1.0 Generating Networks/1.0.2 Hyperbolic/PSO-N100.py", "pso_n100")
_WAXMAN = _generator_module("1.0 Generating Networks/1.0.1 Euclidean/Waxman100.py", "waxman100")
from netgeom.design import GENERATION_LOG, SPECTRA, VALIDATION, by_name, load_config, networks_path, observables_path  # noqa: E402
from netgeom.observables import LABELS  # noqa: E402
from netgeom.workflow import load_graphs  # noqa: E402

CFG = load_config()
M = CFG["ensemble_size"]
SPEC = SPECTRA
VAL = VALIDATION
COLS = json.load(open(SPEC / "observable_set.json"))["observables"]
REFS = ["hyperbolic_ref", "waxman_ref", "er_hyperbolic_ref", "dp_hyperbolic_ref", "er_waxman_ref", "dp_waxman_ref"]
DATASETS = list(CFG["empirical"]["datasets"])
SHORT = {"hyperbolic_ref": "Hyperbolic", "hyperbolic_N1000": "Hyperbolic, N = 1000", "waxman_ref": "Waxman", "er_hyperbolic_ref": "ER (hyp.)",
         "dp_hyperbolic_ref": "DP (hyp.)", "er_waxman_ref": "ER (Wax.)", "dp_waxman_ref": "DP (Wax.)",
         **{f"empirical_{d}": NAMES[d] for d in DATASETS},
         **{f"er_empirical_{d}": f"ER ({NAMES[d].lower()})" for d in DATASETS},
         **{f"dp_empirical_{d}": f"DP ({NAMES[d].lower()})" for d in DATASETS}}
GROUP_LABEL = {"ref": "reference", "N50": "N = 50", "N200": "N = 200", "N1000": "N = 1000", "T0.3": "T = 0.3",
               "T0.7": "T = 0.7", "k4": "k = 4", "k8": "k = 8", "gamma2.0": "γ = 2.0", "gamma3.0": "γ = 3.0",
               "alpha0.1": "α = 0.1", "alpha0.3": "α = 0.3"}


def spread(values, gap):
    """Label positions close to `values` but at least `gap` apart (keeps the original order)."""
    v = np.asarray(values, float)
    order = np.argsort(v)
    out = v[order].copy()
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + gap)
    shift = (out - v[order]).mean() / 2          # centre the block on the data
    res = np.empty_like(out)
    res[order] = out - shift
    return res


def summary() -> pd.DataFrame:
    return pd.read_csv(SPEC / "summary.csv")


def family(name: str) -> str:
    """Colour key of an ensemble: model for synthetic data, 'empirical', or the null type."""
    if name.startswith("er_"):
        return "er"
    if name.startswith("dp_"):
        return "dp"
    return name.split("_")[0]


def color_of(name: str) -> str:
    return COLORS[family(name)]


def corr_matrix(name: str) -> np.ndarray:
    c = pd.read_csv(SPEC / "correlations.csv")
    c = c[c.ensemble == name]
    return c.pivot(index="observable_a", columns="observable_b", values="r").loc[COLS, COLS].to_numpy()


def leading_order(name: str = "hyperbolic_ref") -> list[str]:
    """Observables sorted by their signed loading on mode 1 (used for every heatmap)."""
    v = pd.read_csv(SPEC / "eigenvectors.csv")
    v = v[(v.ensemble == name) & (v["mode"] == 1)].set_index("observable").loading
    return list(v.loc[COLS].sort_values(ascending=False).index)


def _heat(ax, C, labels, show_labels=True, vmax=1.0):
    im = ax.imshow(C, cmap=DIVERGING, vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    if show_labels:
        ax.set_xticklabels([LABELS[c] for c in labels], rotation=90, fontsize=6)
        ax.set_yticklabels([LABELS[c] for c in labels], fontsize=6)
    else:
        ax.set_xticklabels([])
        ax.set_yticklabels([])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


# =========================================================================== Figure 1: workflow
def _rngs(name: str, i: int):
    """The random streams [network, er, dp] of realization i, as in netgeom/design.py (realization_rngs)."""
    return [np.random.default_rng(s) for s in np.random.SeedSequence([CFG["seed"], by_name(name)["id"], i]).spawn(3)]


def _check_stored(name: str, i: int, G) -> None:
    """If the generated networks are present locally, confirm the regenerated one is identical."""
    path = networks_path(name)
    if path.exists():
        assert sorted(G.edges()) == sorted(load_graphs(path)[i].edges()), f"{name}[{i}] differs from stored network"


def hyperbolic_example(i: int):
    e = by_name("hyperbolic_ref")
    p = e["params"]
    log = pd.read_csv(GENERATION_LOG).set_index("ensemble")
    model = _PSO.PSOInspiredHyperbolicGraph(p["N"], p["T"], p["k"], p["gamma"], R=log.loc["hyperbolic_ref", "R"])
    G, attrs = model.generate(_rngs("hyperbolic_ref", i)[0])
    xy = {"r": attrs["radius"], "theta": attrs["angle"]}
    _check_stored("hyperbolic_ref", i, G)
    return G, xy


def data_example_networks() -> pd.DataFrame:
    """Three hyperbolic reference networks with coordinates (regenerated from their seeds)."""
    rows = []
    for i in range(3):
        G, xy = hyperbolic_example(i)
        rmax = xy["r"].max()
        for a, b in G.edges():
            rows.append({"realization": i + 1, "kind": "edge", "a": a, "b": b})
        for n in G.nodes():
            rows.append({"realization": i + 1, "kind": "node", "a": n, "degree": G.degree(n),
                         "x": xy["r"][n] / rmax * np.cos(xy["theta"][n]), "y": xy["r"][n] / rmax * np.sin(xy["theta"][n])})
    return pd.DataFrame(rows)


def _draw_network(ax, nodes, edges, color, disk=True):
    pos = nodes.set_index("a")[["x", "y"]]
    for a, b in edges[["a", "b"]].to_numpy(int):
        ax.plot(*pos.loc[[a, b]].to_numpy().T, color=color, lw=0.3, alpha=0.45, zorder=1)
    deg = nodes.degree.to_numpy()
    ax.scatter(nodes.x, nodes.y, s=1.5 + 10 * np.sqrt(deg / max(deg.max(), 1)), c=[color if d else "white" for d in deg],
               edgecolors=color, linewidths=0.3, zorder=2)
    if disk:
        ax.add_patch(__import__("matplotlib").patches.Circle((0, 0), 1.03, fill=False, ec=RULE, lw=0.5))
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_example_networks(fig, spec, df, letter=None):
    sub = spec.subgridspec(3, 1, hspace=0.08)
    for i in range(3):
        ax = fig.add_subplot(sub[i])
        d = df[df.realization == i + 1]
        _draw_network(ax, d[d.kind == "node"], d[d.kind == "edge"], COLORS["hyperbolic"])
        if i == 0:
            title(ax, "Realizations", letter)
    ax.scatter([0, 0, 0], [-1.2, -1.32, -1.44], s=1.2, color=INK2, clip_on=False)   # "and so on"


def data_feature_matrix() -> pd.DataFrame:
    df = pd.read_csv(observables_path("hyperbolic_ref")).iloc[:M]
    z = (df[COLS] - df[COLS].mean()) / df[COLS].std(ddof=1)
    out = z.iloc[:24][leading_order()]
    out.insert(0, "realization", range(1, 25))
    return out


def draw_feature_matrix(fig, spec, df, letter=None):
    ax = fig.add_subplot(spec)
    Z = df.drop(columns="realization").to_numpy()
    ax.imshow(Z, cmap=DIVERGING, vmin=-2.5, vmax=2.5, aspect="auto", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([0, 23])
    ax.set_yticklabels(["1", "24"])
    ax.set_xlabel(f"{Z.shape[1]} observables (z-scores)")
    ax.set_ylabel("realization")
    for s in ax.spines.values():
        s.set_visible(False)
    title(ax, "Observable matrix X", letter)


def data_correlation_ref() -> pd.DataFrame:
    order = leading_order()
    C = pd.DataFrame(corr_matrix("hyperbolic_ref"), index=COLS, columns=COLS).loc[order, order]
    return C.reset_index(names="observable")


def draw_correlation_small(fig, spec, df, letter=None):
    ax = fig.add_subplot(spec)
    _heat(ax, df.drop(columns="observable").to_numpy(), list(df.observable), show_labels=False)
    ax.set_xlabel("observables")
    title(ax, "Correlation matrix C", letter)


def draw_correlation_ref(fig, spec, df, letter=None):
    ax = fig.add_subplot(spec)
    im = _heat(ax, df.drop(columns="observable").to_numpy(), list(df.observable))
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=[-1, 0, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, length=0)
    cb.set_label("Pearson r", fontsize=6)
    title(ax, "Hyperbolic reference: observable correlations", letter)


def data_spectrum_ref() -> pd.DataFrame:
    ev = pd.read_csv(SPEC / "eigenvalues.csv")
    return ev[ev.ensemble.isin(["hyperbolic_ref", "waxman_ref"])]


def draw_spectrum_small(fig, spec, df, letter=None):
    ax = fig.add_subplot(spec)
    d = df[df.ensemble == "hyperbolic_ref"]
    ax.bar(d["mode"], d.eigenvalue, width=0.7, color=COLORS["hyperbolic"], lw=0)
    ax.plot(d["mode"], d.null_q95, color=INK2, lw=0.8, ls="--")
    ax.legend(handles=[Line2D([], [], color=INK2, lw=0.8, ls="--")], labels=["independent\nobservables"],
              loc="upper right", fontsize=6, handlelength=2)
    ax.set_xlabel("mode k")
    ax.set_ylabel(r"eigenvalue $\lambda_k$")
    ax.set_xticks([1, 5, 10, 15])
    title(ax, "Spectrum of C", letter)


# =========================================================================== Figure 2: models
def data_model_examples() -> pd.DataFrame:
    """One realization of each reference model; ER and DP drawn at the hyperbolic node positions."""
    ex = data_example_networks()
    hyp_nodes = ex[(ex.realization == 1) & (ex.kind == "node")]
    rows = [ex[ex.realization == 1].assign(model="hyperbolic")]
    for null in ("er", "dp"):
        G0, _ = hyperbolic_example(0)
        _, rng_er, rng_dp = _rngs(f"{null}_hyperbolic_ref", 0)
        G = (models.er_graph(G0.number_of_nodes(), G0.number_of_edges(), rng_er) if null == "er"
             else models.degree_preserving(G0, rng_dp, CFG["nulls"]["swaps_per_edge"])[0])
        _check_stored(f"{null}_hyperbolic_ref", 0, G)
        deg = dict(G.degree())
        rows.append(pd.DataFrame([{"kind": "edge", "a": a, "b": b} for a, b in G.edges()]).assign(model=null))
        rows.append(hyp_nodes.assign(model=null, degree=hyp_nodes.a.map(deg)))
    e = by_name("waxman_ref")
    log = pd.read_csv(GENERATION_LOG).set_index("ensemble")
    model = _WAXMAN.WaxmanGraph(e["params"]["N"], e["params"]["k"], e["params"]["alpha"], q=log.loc["waxman_ref", "q"])
    G, xy = model.generate(_rngs("waxman_ref", 0)[0])
    _check_stored("waxman_ref", 0, G)
    rows.append(pd.DataFrame([{"kind": "edge", "a": a, "b": b} for a, b in G.edges()]).assign(model="waxman"))
    rows.append(pd.DataFrame([{"kind": "node", "a": n, "degree": G.degree(n), "x": 2 * xy["xy"][n, 0] - 1,
                               "y": 2 * xy["xy"][n, 1] - 1} for n in G.nodes()]).assign(model="waxman"))
    return pd.concat(rows, ignore_index=True).drop(columns="realization", errors="ignore")


def draw_model_examples(fig, spec, df, letter=None):
    sub = spec.subgridspec(1, 4, wspace=0.08)
    for j, m in enumerate(["hyperbolic", "waxman", "er", "dp"]):
        ax = fig.add_subplot(sub[j])
        d = df[df.model == m]
        _draw_network(ax, d[d.kind == "node"], d[d.kind == "edge"], COLORS[m], disk=(m != "waxman"))
        if m == "waxman":
            ax.add_patch(__import__("matplotlib").patches.Rectangle((-1.03, -1.03), 2.06, 2.06, fill=False, ec=RULE, lw=0.5))
        ax.set_title(NAMES[m], loc="center", fontsize=6.5, color=INK)
        if j == 0:
            letter_at(ax, -0.05, 1.12, letter)


STAT_PANEL = ["transitivity", "degree_cv", "avg_path_length", "four_point_delta"]


def data_model_statistics() -> pd.DataFrame:
    frames = []
    for name, m in [("hyperbolic_ref", "hyperbolic"), ("waxman_ref", "waxman"),
                    ("er_hyperbolic_ref", "er"), ("dp_hyperbolic_ref", "dp")]:
        d = pd.read_csv(observables_path(name)).iloc[:M][STAT_PANEL + ["mean_degree"]]
        frames.append(d.assign(model=m))
    return pd.concat(frames, ignore_index=True)


def draw_model_statistics(fig, spec, df, letter=None):
    sub = spec.subgridspec(1, len(STAT_PANEL), wspace=0.55)
    order = ["hyperbolic", "waxman", "er", "dp"]
    rng = np.random.default_rng(0)
    for j, s in enumerate(STAT_PANEL):
        ax = fig.add_subplot(sub[j])
        for i, m in enumerate(order):
            v = df.loc[df.model == m, s].dropna().to_numpy()
            ax.scatter(i + rng.uniform(-0.22, 0.22, len(v)), v, s=1.2, color=COLORS[m], alpha=0.35, lw=0)
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([i - 0.3, i + 0.3], [med, med], color=INK, lw=0.9)
            ax.plot([i, i], [q1, q3], color=INK, lw=0.6)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["Hyp.", "Wax.", "ER", "DP"], rotation=0, fontsize=6)
        ax.set_xlim(-0.6, 3.6)
        ax.set_title(LABELS[s], loc="center", fontsize=6.5)
        if j == 0:
            letter_at(ax, -0.45, 1.13, letter)


# =========================================================================== Figure 3: synthetic spectra
def draw_spectra_ref(fig, spec, df, letter=None):
    ax = fig.add_subplot(spec)
    for name, m in [("hyperbolic_ref", "hyperbolic"), ("waxman_ref", "waxman")]:
        d = df[df.ensemble == name]
        ax.plot(d["mode"], d.eigenvalue, marker=MARKERS[m], color=COLORS[m], ms=3, lw=1, label=NAMES[m])
    d = df[df.ensemble == "hyperbolic_ref"]
    ax.plot(d["mode"], d.null_q95, color=INK2, ls="--", lw=0.8)
    ax.text(d["mode"].max(), d.null_q95.iloc[-1] * 1.6, "shuffled (95th pct.)", ha="right", fontsize=6, color=INK2)
    ax.legend(loc="lower left", fontsize=6)
    ax.set_yscale("log")
    ax.set_xlabel("mode k")
    ax.set_ylabel(r"eigenvalue $\lambda_k$")
    ax.set_xticks([1, 5, 10, 15])
    title(ax, "Correlation spectra, M = 200", letter)


def data_concentration_synthetic() -> pd.DataFrame:
    s = summary()
    return s[s.model.isin(["hyperbolic", "waxman"])][["ensemble", "model", "group", "lambda1_share", "lambda1_share_ci_low",
                                                     "lambda1_share_ci_high", "null_lambda1_share_q95"]]


def draw_concentration_synthetic(fig, spec, df, letter=None):
    ax = fig.add_subplot(spec)
    y = 0
    ticks, labels = [], []
    for m in ("hyperbolic", "waxman"):
        d = df[df.model == m]
        d = pd.concat([d[d.group == "ref"], d[d.group != "ref"]])
        for _, r in d.iterrows():
            ax.plot([r.lambda1_share_ci_low, r.lambda1_share_ci_high], [y, y], color=COLORS[m], lw=0.9)
            ax.plot(r.lambda1_share, y, marker=MARKERS[m], color=COLORS[m], ms=3.2,
                    mfc="white" if r.group == "ref" else COLORS[m])
            ax.plot(r.null_lambda1_share_q95, y, marker="|", color=INK2, ms=4)
            ticks.append(y)
            labels.append(GROUP_LABEL.get(r.group, r.group))
            y -= 1
        ax.text(ax.get_xlim()[0] if False else 0.0, y + 0.4, "", fontsize=6)
        y -= 0.8
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel(r"leading-mode share $\lambda_1/p$ (95 % BCa interval)")
    ax.set_xlim(0, None)
    ax.legend(handles=[Line2D([], [], marker="o", color=COLORS["hyperbolic"], ms=3, label="Hyperbolic"),
                       Line2D([], [], marker="D", color=COLORS["waxman"], ms=3, label="Waxman"),
                       Line2D([], [], marker="|", color=INK2, ls="", ms=5, label="shuffled 95th pct.")],
              loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=6)
    title(ax, "Concentration across parameters", letter)


def data_loadings_synthetic() -> pd.DataFrame:
    v = pd.read_csv(SPEC / "eigenvectors.csv")
    v = v[(v["mode"] == 1) & v.ensemble.isin(["hyperbolic_ref", "waxman_ref"])]
    w = v.pivot(index="observable", columns="ensemble", values="loading")
    w["waxman_ref"] *= np.sign(w.hyperbolic_ref @ w.waxman_ref)    # eigenvector signs are arbitrary: align to hyperbolic
    return w.loc[leading_order()[::-1]].reset_index()


def draw_loadings_synthetic(fig, spec, df, letter=None):
    ax = fig.add_subplot(spec)
    y = np.arange(len(df))
    ax.barh(y + 0.19, df.hyperbolic_ref, height=0.36, color=COLORS["hyperbolic"], label="Hyperbolic")
    ax.barh(y - 0.19, df.waxman_ref, height=0.36, color=COLORS["waxman"], label="Waxman")
    ax.axvline(0, color=INK2, lw=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[o] for o in df.observable], fontsize=6)
    ax.set_xlabel(r"loading on $v_1$ (Waxman sign aligned)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=2, fontsize=6)
    title(ax, "Leading mode", letter)


# =========================================================================== Figure 4: reliability
def data_convergence() -> pd.DataFrame:
    c = pd.read_csv(VAL / "convergence.csv")
    g = c.groupby(["ensemble", "M"])
    return pd.DataFrame({
        "lambda1_median": g.lambda1_share.median(), "lambda1_q25": g.lambda1_share.quantile(0.25),
        "lambda1_q75": g.lambda1_share.quantile(0.75), "null_median": g.null_lambda1_share.median(),
        "cos_median": g.cos_v1_to_full.median(), "cos_q05": g.cos_v1_to_full.quantile(0.05)}).reset_index()


CONV = [("hyperbolic_ref", "hyperbolic"), ("waxman_ref", "waxman"), ("er_hyperbolic_ref", "er"), ("dp_hyperbolic_ref", "dp")]


def draw_convergence(fig, spec, df, letter=None):
    ax = fig.add_subplot(spec)
    for name, m in CONV:
        d = df[df.ensemble == name]
        ax.fill_between(d.M, d.lambda1_q25, d.lambda1_q75, color=COLORS[m], alpha=0.15, lw=0)
        ax.plot(d.M, d.lambda1_median, color=COLORS[m], marker=MARKERS[m], ms=2.5, label=SHORT[name])
    d = df[df.ensemble == "hyperbolic_ref"]
    ax.plot(d.M, d.null_median, color=COLORS["shuffle"], ls="--", lw=1, label="shuffled")
    ax.set_xscale("log")
    ax.set_xlabel("realizations M")
    ax.set_ylabel(r"$\lambda_1/p$ (median, IQR)")
    ax.legend(fontsize=6, loc="lower right", bbox_to_anchor=(1, 0.22), ncol=3, columnspacing=0.6, handlelength=1.2, handletextpad=0.4)
    title(ax, "Concentration falls as M grows", letter)


def draw_mode_convergence(fig, spec, df, letter=None):
    ax = fig.add_subplot(spec)
    for name, m in CONV:
        d = df[df.ensemble == name]
        ax.plot(d.M, d.cos_median, color=COLORS[m], marker=MARKERS[m], ms=2.5)
        ax.plot(d.M, d.cos_q05, color=COLORS[m], ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("realizations M")
    ax.set_ylabel(r"|cos| between $v_1$(M) and $v_1$(1000)")
    ax.text(0.97, 0.05, "solid: median\ndotted: 5th percentile", transform=ax.transAxes, ha="right", fontsize=6, color=INK2)
    title(ax, "Leading mode from small ensembles", letter)


def data_stability() -> pd.DataFrame:
    s = pd.read_csv(VAL / "stability.csv").assign(kind="parameter variation")
    b = pd.read_csv(VAL / "stability_baseline.csv").assign(kind="same parameters", variation="")
    return pd.concat([s, b], ignore_index=True)


def draw_stability(fig, spec, df, letter=None):
    ax = fig.add_subplot(spec)
    for i, m in enumerate(("hyperbolic", "waxman")):
        b = df[(df.model == m) & (df.kind == "same parameters")].cos_v1
        parts = ax.violinplot(b, positions=[i], widths=0.7, showextrema=False)
        for p in parts["bodies"]:
            p.set_facecolor(COLORS["shuffle"])
            p.set_alpha(0.7)
            p.set_edgecolor("none")
        ax.plot([i - 0.25, i + 0.25], [b.quantile(0.05)] * 2, color=INK2, lw=0.7, ls="--")
        v = df[(df.model == m) & (df.kind == "parameter variation")]
        ax.scatter(np.full(len(v), i) + np.linspace(-0.18, 0.18, len(v)), v.cos_v1, color=COLORS[m],
                   marker=MARKERS[m], s=9, zorder=3, edgecolor="white", lw=0.3)
        out = v[v.cos_v1 < b.quantile(0.05)]
        for (_, r), ylab in zip(out.iterrows(), spread(out.cos_v1, 0.03)):
            ax.annotate(GROUP_LABEL.get(r.variation, r.variation), (i + 0.2, r.cos_v1), xytext=(i + 0.42, ylab),
                        fontsize=6, color=INK2, va="center", arrowprops=dict(arrowstyle="-", color=RULE, lw=0.5))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Hyperbolic", "Waxman"])
    ax.set_xlim(-0.6, 1.9)
    ax.set_ylabel(r"|cos| of $v_1$ with reference")
    title(ax, "Does the leading mode move?", letter)


def data_redundancy() -> pd.DataFrame:
    r = pd.read_csv(VAL / "redundancy.csv")
    keep = REFS[:4] + [f"empirical_{d}" for d in DATASETS]
    return r[r.ensemble.isin(keep)]


def draw_redundancy(fig, spec, df, letter=None):
    ax = fig.add_subplot(spec)
    ylab = spread(df.lambda1_share_reduced, 0.03)
    for (_, r), yl in zip(df.iterrows(), ylab):
        c = color_of(r.ensemble)
        ax.plot([0, 1], [r.lambda1_share, r.lambda1_share_reduced], color=c, lw=0.9, marker=MARKERS[family(r.ensemble)], ms=2.8)
        ax.annotate(f"{SHORT[r.ensemble]} ({int(r.p_reduced)})", (1.03, r.lambda1_share_reduced), xytext=(1.12, yl),
                    fontsize=6, va="center", color=INK, arrowprops=dict(arrowstyle="-", color=RULE, lw=0.5))
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"all {len(COLS)}", "one per\n|r| > 0.9 group"])
    ax.set_xlim(-0.2, 1.9)
    ax.set_ylabel(r"$\lambda_1/p$")
    title(ax, "Removing near-duplicates", letter)


# =========================================================================== Figure 5: geometry vs other constraints
def data_null_pairs() -> pd.DataFrame:
    s = summary().set_index("ensemble")
    rows = []
    for name, r in s[s.model.isin(["hyperbolic", "waxman"])].iterrows():
        rows.append({"model": r.model, "group": r.group, "real": r.lambda1_share,
                     "er": s.loc[f"er_{name}", "lambda1_share"], "dp": s.loc[f"dp_{name}", "lambda1_share"],
                     "shuffle_q95": r.null_lambda1_share_q95})
    return pd.DataFrame(rows)


def draw_null_pairs(fig, spec, df, letter=None):
    sub = spec.subgridspec(1, 2, wspace=0.08, width_ratios=[9, 7])
    for j, m in enumerate(("hyperbolic", "waxman")):
        ax = fig.add_subplot(sub[j])
        d = df[df.model == m]
        d = pd.concat([d[d.group == "ref"], d[d.group != "ref"]]).reset_index(drop=True)
        x = np.arange(len(d))
        for i, r in d.iterrows():
            ax.plot([i, i], [min(r.real, r.er, r.dp), max(r.real, r.er, r.dp)], color=RULE, lw=0.8, zorder=1)
        ax.scatter(x, d.er, marker=MARKERS["er"], color=COLORS["er"], s=10, label="Erdős–Rényi", zorder=2)
        ax.scatter(x, d.dp, marker=MARKERS["dp"], color=COLORS["dp"], s=10, label="degree-preserving", zorder=2)
        ax.scatter(x, d.real, marker=MARKERS[m], color=COLORS[m], s=12, label=NAMES[m], zorder=3)
        ax.plot(x, d.shuffle_q95, color=COLORS["shuffle"], ls="--", lw=0.8, label="shuffled 95th pct.")
        ax.set_xticks(x)
        ax.set_xticklabels([GROUP_LABEL.get(g, g) for g in d.group], rotation=60, ha="right", fontsize=6)
        ax.set_ylim(0, max(df[["real", "er", "dp"]].max()) * 1.12)
        if j == 0:
            ax.set_ylabel(r"$\lambda_1/p$")
            title(ax, "Geometric models and their randomized versions", letter)
        else:
            ax.set_yticklabels([])
        ax.legend(fontsize=6, loc="lower left", bbox_to_anchor=(0, 0.27), ncol=2, handletextpad=0.3, columnspacing=0.8)


def _pair_matrix(df, value, names):
    g = df.groupby(["ensemble_a", "ensemble_b"])[value].mean()
    out = pd.DataFrame(np.nan, index=names, columns=names)
    for (a, b), v in g.items():
        if a in names and b in names:
            out.loc[a, b] = out.loc[b, a] = v
    return out


def data_model_distance() -> pd.DataFrame:
    d = pd.read_csv(VAL / "model_distance.csv")
    return _pair_matrix(d, "rms_difference", REFS).reset_index(names="ensemble")


def _annotated(ax, A, labels, cmap, vmin, vmax, fmt):
    ax.imshow(A, cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            v = A[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6,
                    color="white" if (v - vmin) / (vmax - vmin) > 0.6 else INK)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=6)
    ax.set_yticklabels(labels, fontsize=6)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def draw_model_distance(fig, spec, df, letter=None):
    from style import SEQUENTIAL
    ax = fig.add_subplot(spec)
    A = df.drop(columns="ensemble").to_numpy()
    _annotated(ax, A, [SHORT[n] for n in df.ensemble], SEQUENTIAL, 0, np.nanmax(A), "{:.2f}")
    title(ax, "Difference of correlation matrices (RMS)", letter)


def data_mode_similarity_models() -> pd.DataFrame:
    d = pd.read_csv(VAL / "model_distance.csv")
    return _pair_matrix(d, "cos_v1", REFS).reset_index(names="ensemble")


def draw_mode_similarity_models(fig, spec, df, letter=None):
    from style import SEQUENTIAL
    ax = fig.add_subplot(spec)
    A = df.drop(columns="ensemble").to_numpy()
    _annotated(ax, A, [SHORT[n] for n in df.ensemble], SEQUENTIAL, 0, 1, "{:.2f}")
    title(ax, r"Similarity of leading modes, |cos|", letter)


# =========================================================================== Figure 6: empirical networks
def data_concentration_empirical() -> pd.DataFrame:
    s = summary().set_index("ensemble")
    rows = []
    for name in [f"empirical_{d}" for d in DATASETS] + ["hyperbolic_ref", "waxman_ref"]:
        for kind, n in (("real", name), ("er", f"er_{name}"), ("dp", f"dp_{name}")):
            r = s.loc[n]
            rows.append({"ensemble": name, "kind": kind, "lambda1_share": r.lambda1_share, "ci_low": r.lambda1_share_ci_low,
                         "ci_high": r.lambda1_share_ci_high, "shuffle_q95": r.null_lambda1_share_q95})
    return pd.DataFrame(rows)


def draw_concentration_empirical(fig, spec, df, letter=None):
    ax = fig.add_subplot(spec)
    names = list(dict.fromkeys(df.ensemble))
    for i, name in enumerate(names):
        d = df[df.ensemble == name].set_index("kind")
        for off, kind in ((-0.22, "real"), (0.0, "er"), (0.22, "dp")):
            r = d.loc[kind]
            c = color_of(name) if kind == "real" else COLORS[kind]
            mk = MARKERS[family(name)] if kind == "real" else MARKERS[kind]
            ax.plot([i + off] * 2, [r.ci_low, r.ci_high], color=c, lw=0.9)
            ax.plot(i + off, r.lambda1_share, marker=mk, color=c, ms=3.4)
        ax.plot([i - 0.32, i + 0.32], [d.loc["real", "shuffle_q95"]] * 2, color=COLORS["shuffle"], ls="--", lw=0.8)
    ax.axvline(len(DATASETS) - 0.5, color=RULE, lw=0.6)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([SHORT[n] for n in names], fontsize=6)
    ax.set_ylabel(r"$\lambda_1/p$ (95 % BCa interval)")
    ax.set_ylim(0, None)
    ax.legend(handles=[Line2D([], [], marker="s", color=COLORS["empirical"], ms=3, label="network"),
                       Line2D([], [], marker="^", color=COLORS["er"], ms=3, ls="", label="Erdős–Rényi"),
                       Line2D([], [], marker="v", color=COLORS["dp"], ms=3, ls="", label="degree-preserving"),
                       Line2D([], [], color=COLORS["shuffle"], ls="--", label="shuffled 95th pct.")],
              fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, columnspacing=0.8, handletextpad=0.3)
    title(ax, "Real networks and their randomized versions", letter)


def data_cumulative_empirical() -> pd.DataFrame:
    ev = pd.read_csv(SPEC / "eigenvalues.csv")
    keep = [f"{p}empirical_{d}" for d in DATASETS for p in ("", "er_", "dp_")]
    return ev[ev.ensemble.isin(keep)][["ensemble", "mode", "share", "cumulative_share"]]


def draw_cumulative_empirical(fig, spec, df, letter=None):
    sub = spec.subgridspec(1, len(DATASETS), wspace=0.15)
    for j, d in enumerate(DATASETS):
        ax = fig.add_subplot(sub[j])
        for p, kind in (("er_", "er"), ("dp_", "dp"), ("", "empirical")):
            x = df[df.ensemble == f"{p}empirical_{d}"]
            ax.plot(x["mode"], x.cumulative_share, color=COLORS[kind], marker=MARKERS[kind], ms=2, lw=0.9)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([1, 5, 10, 15])
        ax.set_title(NAMES[d], loc="center", fontsize=6.5)
        ax.set_xlabel("modes")
        if j == 0:
            ax.set_ylabel("cumulative variance")
            letter_at(ax, -0.42, 1.1, letter)
        else:
            ax.set_yticklabels([])


def data_empirical_distance() -> pd.DataFrame:
    d = pd.read_csv(VAL / "empirical_distance.csv")
    long = d.melt(id_vars=["dataset", "repeat"], var_name="comparison", value_name="rms_difference")
    g = long.groupby(["dataset", "comparison"]).rms_difference
    return pd.DataFrame({"median": g.median(), "q05": g.quantile(0.05), "q95": g.quantile(0.95)}).reset_index()


def draw_empirical_distance(fig, spec, df, letter=None):
    ax = fig.add_subplot(spec)
    kinds = [("real_vs_real", "empirical", "two halves of the subsamples"), ("real_vs_er", "er", "vs Erdős–Rényi"),
             ("real_vs_dp", "dp", "vs degree-preserving")]
    for i, d in enumerate(DATASETS):
        for off, (comp, key, lab) in zip((-0.22, 0, 0.22), kinds):
            r = df[(df.dataset == d) & (df.comparison == comp)].iloc[0]
            ax.plot([i + off] * 2, [r.q05, r.q95], color=COLORS[key], lw=0.9)
            ax.plot(i + off, r["median"], marker=MARKERS[key], color=COLORS[key], ms=3.4, ls="", label=lab if i == 0 else None)
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels([NAMES[d] for d in DATASETS])
    ax.set_ylim(0, None)
    ax.set_ylabel("RMS difference of correlations\n(median, 5–95 %)")
    ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, columnspacing=0.8, handletextpad=0.3)
    title(ax, "Is the correlation pattern distinctive?", letter)


def data_loadings_all() -> pd.DataFrame:
    v = pd.read_csv(SPEC / "eigenvectors.csv")
    names = ["hyperbolic_ref", "waxman_ref"] + [f"empirical_{d}" for d in DATASETS]
    v = v[(v["mode"] == 1) & v.ensemble.isin(names)]
    out = v.pivot(index="observable", columns="ensemble", values="loading").loc[leading_order(), names]
    # orient every vector to agree with the hyperbolic one (sign is arbitrary)
    for n in names:
        if out[n] @ out["hyperbolic_ref"] < 0:
            out[n] = -out[n]
    return out.reset_index()


def draw_loadings_all(fig, spec, df, letter=None):
    ax = fig.add_subplot(spec)
    A = df.drop(columns="observable").to_numpy()
    lim = np.abs(A).max()
    im = ax.imshow(A, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, length=0)
    cb.set_label("loading", fontsize=6)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([LABELS[o] for o in df.observable], fontsize=6)
    cols = list(df.columns[1:])
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([SHORT[c] for c in cols], rotation=45, ha="right", fontsize=6)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    title(ax, r"Loadings on $v_1$ (aligned in sign)", letter)


def data_mode_similarity_all() -> pd.DataFrame:
    d = pd.read_csv(VAL / "mode_similarity.csv")
    names = ["hyperbolic_ref", "waxman_ref", "er_hyperbolic_ref", "dp_hyperbolic_ref"] + [f"empirical_{x}" for x in DATASETS]
    return _pair_matrix(d, "cos_v1", names).reset_index(names="ensemble")


def draw_mode_similarity_all(fig, spec, df, letter=None):
    from style import SEQUENTIAL
    ax = fig.add_subplot(spec)
    A = df.drop(columns="ensemble").to_numpy()
    _annotated(ax, A, [SHORT[n] for n in df.ensemble], SEQUENTIAL, 0, 1, "{:.2f}")
    title(ax, r"Leading modes compared, |cos|", letter)


# =========================================================================== Concept: effective dimensionality
TOY_REGIMES = {"independent": [-1] * 12, "two moderate blocks": [0, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1, -1],
               "one redundant block": [0] * 6 + [-1] * 6}
TOY_RHO = {"independent": 0.0, "two moderate blocks": 0.5, "one redundant block": 0.95}


def data_toy_spectra() -> pd.DataFrame:
    """SIMULATED illustration (not study data): spectra of 12 Gaussian observables
    driven by shared factors, for few (M = 20) and many (M = 1000) realizations."""
    from netgeom import spectral as sp
    rng = np.random.default_rng(7)
    rows = []
    for regime, blocks in TOY_REGIMES.items():
        rho = TOY_RHO[regime]
        for M_ in (20, 1000):
            f = rng.normal(size=(M_, 2))
            X = np.column_stack([rng.normal(size=M_) if g < 0 else np.sqrt(rho) * f[:, g] + np.sqrt(1 - rho) * rng.normal(size=M_)
                                 for g in blocks])
            vals = sp.eig_desc(sp.pearson(X))[0]
            rows += [{"regime": regime, "M": M_, "mode": k + 1, "eigenvalue": vals[k],
                      "mp_edge": sp.marchenko_pastur_edge(12, M_)} for k in range(12)]
    return pd.DataFrame(rows)


def draw_toy_spectra(fig, spec, df, letter=None):
    sub = spec.subgridspec(1, 3, wspace=0.25)
    for j, regime in enumerate(TOY_REGIMES):
        ax = fig.add_subplot(sub[j])
        for off, M_, c in ((-0.2, 20, COLORS["shuffle"]), (0.2, 1000, COLORS["hyperbolic"])):
            d = df[(df.regime == regime) & (df.M == M_)]
            ax.bar(d["mode"] + off, d.eigenvalue, width=0.4, color=c, lw=0, label=f"M = {M_}")
            if M_ == 20:
                ax.axhline(d.mp_edge.iloc[0], color=INK2, ls="--", lw=0.7)
        ax.set_ylim(0, 6.5)
        ax.set_xticks([1, 6, 12])
        ax.set_xlabel("mode k")
        ax.set_title(regime, loc="center", fontsize=6.5)
        if j == 0:
            ax.set_ylabel(r"eigenvalue $\lambda_k$")
            ax.legend(fontsize=6, loc="upper right")
            ax.text(12.4, df[df.M == 20].mp_edge.iloc[0] + 0.15, "independence limit, M = 20", ha="right", fontsize=6, color=INK2)
            letter_at(ax, -0.3, 1.1, letter)
        else:
            ax.set_yticklabels([])


# =========================================================================== Concept: same spectrum
SS_NAMES = ["degree CV", "max degree", "spectral radius", "transitivity", "local clustering", "edge Jaccard",
            "path length", "modularity"]
SS_GROUPS = {"A": [0, 0, 0, 1, 1, 1, -1, -1], "B": [0, 1, -1, 0, 1, -1, 0, 1]}


def data_toy_same_spectrum() -> pd.DataFrame:
    """CONSTRUCTED illustration (not study data): two correlation matrices with
    the same block strengths (0.8 and 0.5) but different block membership."""
    rho = {0: 0.8, 1: 0.5}
    rows = []
    for name, g in SS_GROUPS.items():
        C = np.array([[1.0 if i == j else (rho[g[i]] if g[i] >= 0 and g[i] == g[j] else 0.0)
                       for j in range(8)] for i in range(8)])
        vals = np.sort(np.linalg.eigvalsh(C))[::-1]
        rows += [{"matrix": name, "kind": "r", "a": SS_NAMES[i], "b": SS_NAMES[j], "value": C[i, j]}
                 for i in range(8) for j in range(8)]
        rows += [{"matrix": name, "kind": "eigenvalue", "a": k + 1, "value": vals[k]} for k in range(8)]
    return pd.DataFrame(rows)


def draw_toy_same_spectrum(fig, spec, df, letter=None):
    sub = spec.subgridspec(1, 3, wspace=0.75, width_ratios=[1, 1, 0.9])
    for j, name in enumerate(("A", "B")):
        ax = fig.add_subplot(sub[j])
        d = df[(df.matrix == name) & (df.kind == "r")]
        C = d.pivot(index="a", columns="b", values="value").loc[SS_NAMES, SS_NAMES].to_numpy()
        ax.imshow(C, cmap=DIVERGING, vmin=-1, vmax=1)
        ax.set_xticks(range(8))
        ax.set_xticklabels(SS_NAMES, rotation=60, ha="right", fontsize=6)
        ax.set_yticks(range(8))
        ax.set_yticklabels(SS_NAMES if j == 0 else [], fontsize=6)
        ax.tick_params(length=0)
        ax.set_title(f"ensemble {name}", fontsize=6.5)
        if j == 0:
            letter_at(ax, -0.9, 1.12, letter)
    ax = fig.add_subplot(sub[2])
    for name, c, off in (("A", COLORS["hyperbolic"], -0.2), ("B", COLORS["empirical"], 0.2)):
        d = df[(df.matrix == name) & (df.kind == "eigenvalue")]
        ax.bar(d.a.astype(float) + off, d.value, width=0.4, color=c, lw=0, label=name)
    ax.axhline(1, color=COLORS["shuffle"], ls="--", lw=0.6)
    ax.set_xticks([1, 4, 8])
    ax.set_xlabel("mode k")
    ax.set_ylabel(r"eigenvalue $\lambda_k$")
    ax.set_title("identical spectra", fontsize=6.5)
    ax.legend(fontsize=6, loc="upper right")


# =========================================================================== Supplementary
def data_generator_check() -> pd.DataFrame:
    log = pd.read_csv(GENERATION_LOG)
    log = log[log.model.isin(["hyperbolic", "waxman"])]
    s = summary().set_index("ensemble")
    log["lcc_fraction_mean"] = log.ensemble.map(s.lcc_fraction_mean)
    log = log.sort_values("ensemble", key=lambda c: c.map(lambda n: by_name(n)["id"]))   # design order
    return log[["ensemble", "model", "param_k", "realized_mean_degree", "realized_mean_degree_sd", "lcc_fraction_mean"]]


def draw_generator_check(fig, spec, df, letter=None):
    ax = fig.add_subplot(spec)
    y = 0
    ticks, labels = [], []
    for _, r in df.iterrows():
        c = COLORS[r.model]
        ax.errorbar(r.realized_mean_degree, y, xerr=r.realized_mean_degree_sd, fmt=MARKERS[r.model], color=c, ms=3, lw=0.8)
        ax.plot([r.param_k] * 2, [y - 0.35, y + 0.35], color=INK, lw=1)
        ticks.append(y)
        tag = r.ensemble.split("_", 1)[1]
        labels.append(f"{NAMES[r.model]} · {GROUP_LABEL.get(tag, tag)}")
        y -= 1
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel("realized mean degree (mean ± s.d.); black tick: target k")
    title(ax, "Generators hit their target mean degree", letter)


def data_all_spectra() -> pd.DataFrame:
    ev = pd.read_csv(SPEC / "eigenvalues.csv")
    s = summary().set_index("ensemble")
    ev = ev[ev.ensemble.map(s.model).isin(["hyperbolic", "waxman"])]
    return ev.assign(model=ev.ensemble.map(s.model), group=ev.ensemble.map(s.group))


def draw_all_spectra(fig, spec, df, letter=None):
    sub = spec.subgridspec(1, 2, wspace=0.25)
    for j, m in enumerate(("hyperbolic", "waxman")):
        ax = fig.add_subplot(sub[j])
        d = df[df.model == m]
        for g, x in d.groupby("group"):
            ax.plot(x["mode"], x.eigenvalue, color=COLORS[m], lw=1.4 if g == "ref" else 0.6,
                    alpha=1 if g == "ref" else 0.45)
        ref = d[d.group == "ref"]
        ax.plot(ref["mode"], ref.null_q95, color=INK2, ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.set_xlabel("mode k")
        ax.set_title(NAMES[m], loc="center", fontsize=6.5)
        if j == 0:
            ax.set_ylabel(r"$\lambda_k$")
            letter_at(ax, -0.25, 1.08, letter)


def data_all_correlations() -> pd.DataFrame:
    c = pd.read_csv(SPEC / "correlations.csv")
    names = ["hyperbolic_ref", "waxman_ref", "er_hyperbolic_ref", "dp_hyperbolic_ref"] + [f"empirical_{d}" for d in DATASETS] + ["hyperbolic_N1000"]
    return c[c.ensemble.isin(names)]


def draw_all_correlations(fig, spec, df, letter=None):
    names = list(dict.fromkeys(df.ensemble))
    order = leading_order()
    sub = spec.subgridspec(2, 4, wspace=0.08, hspace=0.25)
    for j, n in enumerate(names[:8]):
        ax = fig.add_subplot(sub[j // 4, j % 4])
        C = df[df.ensemble == n].pivot(index="observable_a", columns="observable_b", values="r").loc[order, order]
        _heat(ax, C.to_numpy(), order, show_labels=(j == 4))
        ax.set_title(SHORT.get(n, n), loc="center", fontsize=6)
        if j == 0:
            letter_at(ax, -0.1, 1.15, letter)


def data_finite_size() -> pd.DataFrame:
    s = summary()
    names = [f"{p}{m}_{g}" for m in ("hyperbolic", "waxman") for g in ("N50", "ref", "N200", "N1000") for p in ("", "er_", "dp_")]
    d = s[s.ensemble.isin(names)].copy()
    d["N"] = d.group.map({"N50": 50, "ref": 100, "N200": 200, "N1000": 1000})
    d["base"] = d.ensemble.str.replace("^(er|dp)_", "", regex=True).str.split("_").str[0]
    d["kind"] = d.ensemble.map(family)
    return d[["ensemble", "base", "kind", "N", "lambda1_share", "lambda1_share_ci_low", "lambda1_share_ci_high"]]


def draw_finite_size(fig, spec, df, letter=None):
    sub = spec.subgridspec(1, 2, wspace=0.3)
    for j, m in enumerate(("hyperbolic", "waxman")):
        ax = fig.add_subplot(sub[j])
        for kind in (m, "er", "dp"):
            d = df[(df.base == m) & (df.kind == kind)].sort_values("N")
            ax.errorbar(d.N, d.lambda1_share, yerr=[d.lambda1_share - d.lambda1_share_ci_low, d.lambda1_share_ci_high - d.lambda1_share],
                        color=COLORS[kind], marker=MARKERS[kind], ms=3, lw=0.9, capsize=0, label=NAMES[kind])
        ax.set_xscale("log")
        ax.set_xticks([50, 100, 200, 1000])
        ax.set_xticklabels(["50", "100", "200", "1000"])
        ax.set_xlabel("nodes N")
        ax.set_ylim(0, None)
        ax.set_title(NAMES[m], loc="center", fontsize=6.5)
        ax.legend(fontsize=6, loc="lower left")
        if j == 0:
            ax.set_ylabel(r"$\lambda_1/p$")
            letter_at(ax, -0.25, 1.08, letter)


PANELS = {
    "example_networks": (data_example_networks, draw_example_networks, (1.1, 3.0)),
    "feature_matrix": (data_feature_matrix, draw_feature_matrix, (1.6, 2.4)),
    "correlation_small": (data_correlation_ref, draw_correlation_small, (1.8, 1.8)),
    "spectrum_small": (data_spectrum_ref, draw_spectrum_small, (1.8, 1.8)),
    "model_examples": (data_model_examples, draw_model_examples, (7.2, 2.0)),
    "model_statistics": (data_model_statistics, draw_model_statistics, (7.2, 1.9)),
    "spectra_ref": (data_spectrum_ref, draw_spectra_ref, (2.4, 2.2)),
    "concentration_synthetic": (data_concentration_synthetic, draw_concentration_synthetic, (2.6, 3.0)),
    "correlation_ref": (data_correlation_ref, draw_correlation_ref, (3.2, 3.0)),
    "loadings_synthetic": (data_loadings_synthetic, draw_loadings_synthetic, (2.6, 3.0)),
    "convergence": (data_convergence, draw_convergence, (2.4, 2.2)),
    "mode_convergence": (data_convergence, draw_mode_convergence, (2.4, 2.2)),
    "stability": (data_stability, draw_stability, (2.4, 2.2)),
    "redundancy": (data_redundancy, draw_redundancy, (2.6, 2.2)),
    "null_pairs": (data_null_pairs, draw_null_pairs, (7.2, 2.3)),
    "model_distance": (data_model_distance, draw_model_distance, (3.0, 2.8)),
    "mode_similarity_models": (data_mode_similarity_models, draw_mode_similarity_models, (3.0, 2.8)),
    "concentration_empirical": (data_concentration_empirical, draw_concentration_empirical, (3.4, 2.4)),
    "cumulative_empirical": (data_cumulative_empirical, draw_cumulative_empirical, (3.6, 1.7)),
    "empirical_distance": (data_empirical_distance, draw_empirical_distance, (2.8, 2.4)),
    "loadings_all": (data_loadings_all, draw_loadings_all, (2.6, 3.0)),
    "mode_similarity_all": (data_mode_similarity_all, draw_mode_similarity_all, (3.2, 3.0)),
    "toy_same_spectrum": (data_toy_same_spectrum, draw_toy_same_spectrum, (5.5, 2.2)),
    "toy_spectra": (data_toy_spectra, draw_toy_spectra, (5.5, 1.9)),
    "generator_check": (data_generator_check, draw_generator_check, (3.4, 3.6)),
    "all_spectra": (data_all_spectra, draw_all_spectra, (5.0, 2.2)),
    "all_correlations": (data_all_correlations, draw_all_correlations, (7.2, 4.2)),
    "finite_size": (data_finite_size, draw_finite_size, (5.0, 2.2)),
}

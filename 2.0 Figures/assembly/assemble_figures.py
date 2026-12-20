"""Assemble the multi-panel figures of the article from the panel functions.

Layouts are defined below with matplotlib GridSpec, so the assembled figures
are produced entirely by code (no manual editing). Panel data are read from
2.0 Figures/source_data/ (run 2.0 Figures/scripts/make_individual.py first).

Output: 2.0 Figures/panels/figure_<n>.{svg,pdf,png}
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrow

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import style  # noqa: E402
from panels import PANELS  # noqa: E402

style.apply()
W = style.DOUBLE


CURRENT = []


def put(fig, cell, pid, letter):
    CURRENT.append((pid, letter))
    df = pd.read_csv(style.FIGURES / "source_data" / f"{pid}.csv")
    PANELS[pid][1](fig, cell, df, letter)


def arrow(fig, x, y, length=0.022):
    """A small grey arrow between panels (drawn, so it does not depend on font glyphs)."""
    fig.add_artist(FancyArrow(x - length / 2, y, length, 0, width=0.004, head_width=0.03, head_length=0.008,
                              length_includes_head=True, color=style.INK2, transform=fig.transFigure))


def figure_1():
    fig = plt.figure(figsize=(W, 2.35))
    gs = fig.add_gridspec(1, 4, width_ratios=[0.7, 1.15, 1.1, 1.1], wspace=0.75)
    groups = []
    for cell, pid, letter in zip(gs, ["example_networks", "feature_matrix", "correlation_small", "spectrum_small"], "abcd"):
        n = len(fig.axes)
        put(fig, cell, pid, letter)
        groups.append(fig.axes[n:])
    # Arrows centred in the gaps between the drawn panels (including their labels), all at the height of the
    # centre of the observable matrix, so none touches a network, label or axis.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    def extent(axes):
        boxes = [inv.transform_bbox(ax.get_tightbbox(renderer)) for ax in axes]
        return min(b.x0 for b in boxes), max(b.x1 for b in boxes)
    xs = [extent(g) for g in groups]
    y = groups[1][0].get_position().y0 + groups[1][0].get_position().height / 2
    for (_, right), (left, _) in zip(xs[:-1], xs[1:]):
        arrow(fig, (right + left) / 2, y)
    return fig


def figure_2():
    fig = plt.figure(figsize=(W, 3.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1], hspace=0.45)
    put(fig, gs[0], "model_examples", "a")
    put(fig, gs[1], "model_statistics", "b")
    return fig


def figure_3():
    fig = plt.figure(figsize=(W, 6.1))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1.2, 1.25], hspace=0.55, wspace=0.55)
    put(fig, gs[0, 0], "spectra_ref", "a")
    put(fig, gs[0, 1], "concentration_synthetic", "b")
    put(fig, gs[1, 0], "loadings_synthetic", "c")
    put(fig, gs[1, 1], "correlation_ref", "d")
    return fig


def figure_4():
    fig = plt.figure(figsize=(W, 4.4))
    gs = fig.add_gridspec(2, 2, hspace=0.6, wspace=0.45)
    for cell, pid, letter in zip(gs, ["convergence", "mode_convergence", "stability", "redundancy"], "abcd"):
        put(fig, cell, pid, letter)
    return fig


def figure_5():
    fig = plt.figure(figsize=(W, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.75, wspace=0.55)
    put(fig, gs[0, :], "null_pairs", "a")
    put(fig, gs[1, 0], "model_distance", "b")
    put(fig, gs[1, 1], "mode_similarity_models", "c")
    return fig


def figure_6():
    fig = plt.figure(figsize=(W, 5.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1], height_ratios=[1, 1.3], hspace=0.6, wspace=0.5)
    put(fig, gs[0, 0], "concentration_empirical", "a")
    put(fig, gs[0, 1], "empirical_distance", "b")
    put(fig, gs[1, 0], "loadings_all", "c")
    put(fig, gs[1, 1], "mode_similarity_all", "d")
    return fig


def figure_s1():
    fig = plt.figure(figsize=(W, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.3], wspace=0.9)
    put(fig, gs[0], "generator_check", "a")
    sub = gs[1].subgridspec(3, 1, hspace=0.75)
    put(fig, sub[0], "all_spectra", "b")
    put(fig, sub[1], "finite_size", "c")
    put(fig, sub[2], "cumulative_empirical", "d")
    return fig


def figure_s2():
    fig = plt.figure(figsize=(W, 4.4))
    put(fig, fig.add_gridspec(1, 1)[0], "all_correlations", None)
    return fig


def figure_concept():
    fig = plt.figure(figsize=(W, 2.2))
    put(fig, fig.add_gridspec(1, 1)[0], "toy_spectra", None)
    return fig


def figure_concept_spectrum():
    fig = plt.figure(figsize=(W, 2.5))
    put(fig, fig.add_gridspec(1, 1, bottom=0.3)[0], "toy_same_spectrum", None)
    return fig


FIGURES = {"figure_concept_dimensionality": figure_concept, "figure_concept_spectrum": figure_concept_spectrum, "figure_1": figure_1, "figure_2": figure_2, "figure_3": figure_3, "figure_4": figure_4,
           "figure_5": figure_5, "figure_6": figure_6, "figure_S1": figure_s1, "figure_S2": figure_s2}

# Purpose and take-home message of each figure (written to 2.0 Figures/FIGURES.md).
MESSAGES = {
    "figure_1": ("Analysis framework", "", "Each network becomes a point in observable space; the spectrum of the observable correlation matrix measures the ensemble's effective dimensionality."),
    "figure_2": ("The four models", "", "Models matched in size and mean degree differ in local statistics; the hyperbolic model has higher clustering and more tree-like distances than its randomized versions."),
    "figure_3": ("Synthetic collective structure", "", "Observables of both geometric models are strongly correlated, well above the shuffled level, with similar concentration across parameters."),
    "figure_4": ("Reliability checks", "", "Small ensembles inflate concentration and destabilize the leading mode; the hyperbolic leading mode shifts with T and N (marginally with gamma)."),
    "figure_5": ("Geometry versus randomized controls", "", "In 17 of 18 configurations a randomized control is at least as concentrated as the geometric ensemble; at the reference point, the correlation pattern separates the hyperbolic model from its controls."),
    "figure_6": ("Real networks", "", "Real networks are not more concentrated than their randomized versions, differ from them in correlation pattern, and have leading modes unlike those of the models."),
    "figure_S1": ("Supplementary: generators, spectra, size", "", "Generators reach their target mean degree; spectra of all configurations; concentration versus N; empirical cumulative variance."),
    "figure_S2": ("Supplementary: correlation matrices", "", "Correlation matrices of the reference ensembles and real networks."),
    "figure_concept_dimensionality": ("Concept (simulated, not study data)", "", "Correlated blocks, finite M and redundancy each produce spectral concentration."),
    "figure_concept_spectrum": ("Concept (constructed matrices, not study data)", "", "Two correlation matrices with different organization can have identical spectra."),
}
LAYOUT = {}   # filled by put(): figure -> panels


def write_manifest():
    lines = ["# Figure manifest", "",
             "Generated by `2.0 Figures/assembly/assemble_figures.py`. Every panel is drawn by `2.0 Figures/scripts/panels.py`",
             "(functions `data_<panel>` and `draw_<panel>`) from the saved results (observable tables and `1.3 Validation/results/`); the numbers it plots are",
             "in `2.0 Figures/source_data/<panel>.csv`. Individual panels: `2.0 Figures/individual/<panel>.{svg,pdf,png}`.", "",
             "| Figure | Content | Take-home message | Panels (source data) | Files |", "|---|---|---|---|---|"]
    for name, (content, _, msg) in MESSAGES.items():
        panels = ", ".join(f"{letter or '–'}: `{pid}`" for pid, letter in LAYOUT.get(name, []))
        lines.append(f"| {name} | {content} | {msg} | {panels} | `2.0 Figures/panels/{name}.{{svg,pdf,png}}` |")
    (style.FIGURES / "FIGURES.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    for name, make in FIGURES.items():
        if len(sys.argv) > 1 and name not in sys.argv[1:]:
            continue
        CURRENT.clear()
        style.save(make(), style.FIGURES / "panels" / name)
        LAYOUT[name] = list(CURRENT)
        print("assembled", name)
    if len(sys.argv) == 1:
        write_manifest()

"""The list of ensembles in the study, and where each one is stored.

The ensembles are built from config/experiment.yaml. Each has a unique name, a
model, its parameters, a size M and an integer id that enters its random seeds
(see the random seeds at the end of this file). Scripts loop over this list, so adding a configuration
to the YAML file is enough to add it to every step.

Outputs live next to the scripts that produce them, following the original
layout of the repository:

  hyperbolic slices   1.0 Generating Networks/1.0.2 Hyperbolic/N100/N100_T0.5_k6_gamma2.5/
                      (N = 1000: .../1.0.2 Hyperbolic/N1000/N1000_T0.5_k6_gamma2.5/)
  Waxman slices       1.0 Generating Networks/1.0.1 Euclidean/N100/N100_k6_alpha0.2/
  null models         1.0 Generating Networks/1.0.3 Null Models/{er,dp}/<source ensemble>/
  empirical           Real World Data (<dataset>)/<ds>_subsamples/ and <ds>_ensemble/
  spectra, checks     1.3 Validation/results/{spectra,validation}/

Every synthetic or null slice folder holds networks.npz (not version-controlled),
observables.csv and correlation_matrix.csv.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]          # repository root
GENERATING = ROOT / "1.0 Generating Networks"
GENERATION_LOG = GENERATING / "generation_log.csv"
VALIDATION_ROOT = ROOT / "1.3 Validation"
SPECTRA = VALIDATION_ROOT / "results" / "spectra"
VALIDATION = VALIDATION_ROOT / "results" / "validation"

DATA_FOLDERS = {"citation": "Real World Data (citation)",
                "email": "Real World Data (email-Enron)",
                "twitch": "Real World Data (twitch)"}


def load_config() -> dict:
    with open(ROOT / "config" / "experiment.yaml") as f:
        return yaml.safe_load(f)


def _label(key: str, value) -> str:
    return f"{key}{value}"


@lru_cache(maxsize=1)
def _ensembles_cached() -> tuple:
    return tuple(_build(load_config()))


def ensembles(cfg: dict | None = None) -> list[dict]:
    """All ensembles (copies). Null-model ensembles ('er', 'dp') point to their 'source' ensemble."""
    items = _build(cfg) if cfg is not None else _ensembles_cached()
    return [dict(e) for e in items]


def _build(cfg: dict) -> list[dict]:
    M = cfg["ensemble_size"]
    out = []

    # hyperbolic: reference plus one-at-a-time variations
    ref = cfg["hyperbolic"]["reference"]
    hyp = [("ref", dict(ref))]
    for key, values in cfg["hyperbolic"]["vary"].items():
        for v in values:
            hyp.append((_label(key, v), {**ref, key: v}))
    hyp.append((_label("N", cfg["size_check"]["N"]), {**ref, "N": cfg["size_check"]["N"]}))
    for tag, params in hyp:
        size = cfg["convergence"]["M_large"] if tag == "ref" else M
        out.append({"name": f"hyperbolic_{tag}", "model": "hyperbolic", "params": params, "M": size, "group": tag})

    # Waxman: same N and k variations, plus the distance scale alpha
    wref = {"N": ref["N"], "k": ref["k"], "alpha": cfg["waxman"]["alpha"]}
    wax = [("ref", dict(wref))]
    for key in ("N", "k"):
        for v in cfg["hyperbolic"]["vary"][key]:
            wax.append((_label(key, v), {**wref, key: v}))
    for a in cfg["waxman"]["vary_alpha"]:
        wax.append((_label("alpha", a), {**wref, "alpha": a}))
    wax.append((_label("N", cfg["size_check"]["N"]), {**wref, "N": cfg["size_check"]["N"]}))
    for tag, params in wax:
        size = cfg["convergence"]["M_large"] if tag == "ref" else M
        out.append({"name": f"waxman_{tag}", "model": "waxman", "params": params, "M": size, "group": tag})

    # empirical subsamples
    for ds, d in cfg["empirical"]["datasets"].items():
        out.append({"name": f"empirical_{ds}", "model": "empirical", "group": ds,
                    "params": {"dataset": ds, "file": d["file"], "n": cfg["empirical"]["subsample_nodes"]},
                    "M": cfg["empirical"]["n_subsamples"]})

    # matched nulls for every ensemble above
    base = list(out)
    for e in base:
        for null in ("er", "dp"):
            out.append({"name": f"{null}_{e['name']}", "model": null, "source": e["name"],
                        "params": {}, "M": e["M"], "group": e["group"]})
    for i, e in enumerate(out):
        e["id"] = i
    return out


def by_name(name: str) -> dict:
    return next(e for e in ensembles() if e["name"] == name)


# --------------------------------------------------------------------------- storage locations
def slice_name(e: dict) -> str:
    """Folder name of a synthetic slice, in the original naming scheme (e.g. N100_T0.5_k6_gamma2.5)."""
    p = e["params"]
    if e["model"] == "hyperbolic":
        return f"N{p['N']}_T{p['T']}_k{p['k']}_gamma{p['gamma']}"
    if e["model"] == "waxman":
        return f"N{p['N']}_k{p['k']}_alpha{p['alpha']}"
    raise ValueError(e["model"])


def ensemble_dir(name: str) -> Path:
    e = by_name(name)
    if e["model"] == "hyperbolic":
        return GENERATING / "1.0.2 Hyperbolic" / ("N1000" if e["params"]["N"] >= 1000 else "N100") / slice_name(e)
    if e["model"] == "waxman":
        return GENERATING / "1.0.1 Euclidean" / ("N1000" if e["params"]["N"] >= 1000 else "N100") / slice_name(e)
    if e["model"] == "empirical":
        ds = e["params"]["dataset"]
        return ROOT / DATA_FOLDERS[ds] / f"{ds}_ensemble"
    return GENERATING / "1.0.3 Null Models" / e["model"] / e["source"]


def networks_path(name: str) -> Path:
    """Generated graphs of an ensemble (compressed edge lists; not version-controlled)."""
    e = by_name(name)
    if e["model"] == "empirical":
        ds = e["params"]["dataset"]
        return ROOT / DATA_FOLDERS[ds] / f"{ds}_subsamples" / "subsamples.npz"
    return ensemble_dir(name) / "networks.npz"


def observables_path(name: str) -> Path:
    """Observable table of an ensemble: one row per realization."""
    e = by_name(name)
    if e["model"] == "empirical":
        ds = e["params"]["dataset"]
        return ensemble_dir(name) / f"{ds}_numeric_observables.csv"
    return ensemble_dir(name) / "observables.csv"


# --------------------------------------------------------------------------- random seeds
# Random seeds of the study, all derived from the master seed in config/experiment.yaml.
#
# Every random quantity has its own stream, so any network, observable value or
# statistic can be reproduced on its own, in any order and on any number of cores.
#
#   realization i of ensemble e     SeedSequence([seed, e.id, i]).spawn(3)
#                                   -> [network, Erdos-Renyi null, degree-preserving null]
#   observables of that realization seed * 1000 + e.id * 10000 + i
#                                   (path-length sources, Louvain, four-point delta)
#   spectral statistics of e        default_rng([seed, e.id, 3])  (bootstrap, shuffle null)
#   validation checks               default_rng([seed, 4])        (one stream, used in a fixed order)
#   hyperbolic R / Waxman q         fixed Monte Carlo seed 0 (calibration is deterministic)

SEED = load_config()["seed"]


def realization_rngs(ensemble_id: int, i: int) -> list[np.random.Generator]:
    """Independent generators for realization i: [network, er null, dp null]."""
    return [np.random.default_rng(s) for s in np.random.SeedSequence([SEED, ensemble_id, i]).spawn(3)]


def observable_seed(ensemble_id: int, i: int) -> int:
    return SEED * 1000 + ensemble_id * 10_000 + i


def spectral_rng(ensemble_id: int) -> np.random.Generator:
    return np.random.default_rng([SEED, ensemble_id, 3])


def validation_rng() -> np.random.Generator:
    return np.random.default_rng([SEED, 4])

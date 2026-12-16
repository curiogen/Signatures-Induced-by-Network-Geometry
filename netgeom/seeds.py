"""Random seeds of the study, all derived from the master seed in config/experiment.yaml.

Every random quantity has its own stream, so any network, observable value or
statistic can be reproduced on its own, in any order and on any number of cores.

  realization i of ensemble e     SeedSequence([seed, e.id, i]).spawn(3)
                                  -> [network, Erdos-Renyi null, degree-preserving null]
  observables of that realization seed * 1000 + e.id * 10000 + i
                                  (path-length sources, Louvain, four-point delta)
  spectral statistics of e        default_rng([seed, e.id, 3])  (bootstrap, shuffle null)
  validation checks               default_rng([seed, 4])        (one stream, used in a fixed order)
  hyperbolic R / Waxman q         fixed Monte Carlo seed 0 (calibration is deterministic)
"""
from __future__ import annotations

import numpy as np

from netgeom.design import load_config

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

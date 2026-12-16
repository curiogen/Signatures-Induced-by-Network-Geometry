"""Do the saved results follow from the code and the seeds?

Regenerates a few networks of the study from their seeds (with the scripts'
own generator classes), measures their observables and compares them with the
saved observable tables; and checks the saved tables against the recorded
checksums. Runs in a few seconds, without the full pipeline.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from netgeom import models
from netgeom.design import ROOT, VALIDATION, by_name, observables_path
from netgeom.observables import OBSERVABLES, compute_observables
from netgeom.design import observable_seed, realization_rngs

CHECKSUMS = VALIDATION.parent / "results_checksums.tsv"


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _saved_row(name, i):
    path = observables_path(name)
    if not path.exists():
        pytest.skip(f"{path.relative_to(ROOT)} not computed")
    return pd.read_csv(path).iloc[i]


def _check(name, i, G):
    row = _saved_row(name, i)
    obs = compute_observables(G, seed=observable_seed(by_name(name)["id"], i))
    for c in OBSERVABLES:
        assert np.isclose(obs[c], row[c], rtol=1e-6, atol=1e-9, equal_nan=True), (name, i, c, obs[c], row[c])


@pytest.mark.parametrize("i", [0, 123])
def test_hyperbolic_realization(i):
    pso = _load("pso_n100_test", "1.0 Generating Networks/1.0.2 Hyperbolic/PSO-N100.py")
    e = by_name("hyperbolic_ref")
    p = e["params"]
    G, _ = pso.PSOInspiredHyperbolicGraph(p["N"], p["T"], p["k"], p["gamma"]).generate(realization_rngs(e["id"], i)[0])
    _check("hyperbolic_ref", i, G)


def test_waxman_realization():
    wax = _load("waxman_test", "1.0 Generating Networks/1.0.1 Euclidean/Waxman100.py")
    e = by_name("waxman_k8")
    p = e["params"]
    G, _ = wax.WaxmanGraph(p["N"], p["k"], p["alpha"]).generate(realization_rngs(e["id"], 5)[0])
    _check("waxman_k8", 5, G)


def test_null_realizations():
    pso = _load("pso_n100_test", "1.0 Generating Networks/1.0.2 Hyperbolic/PSO-N100.py")
    src = by_name("hyperbolic_ref")
    p = src["params"]
    G, _ = pso.PSOInspiredHyperbolicGraph(p["N"], p["T"], p["k"], p["gamma"]).generate(realization_rngs(src["id"], 2)[0])
    er = by_name("er_hyperbolic_ref")
    _check("er_hyperbolic_ref", 2, models.er_graph(G.number_of_nodes(), G.number_of_edges(), realization_rngs(er["id"], 2)[1]))
    dp = by_name("dp_hyperbolic_ref")
    H, complete = models.degree_preserving(G, realization_rngs(dp["id"], 2)[2])
    assert complete
    _check("dp_hyperbolic_ref", 2, H)


def test_saved_results_match_checksums():
    if not CHECKSUMS.exists():
        pytest.skip("no checksum manifest yet")
    rows = [line.split("\t") for line in CHECKSUMS.read_text().splitlines()[1:]]
    assert len(rows) > 0
    for rel, digest in rows:
        path = ROOT / rel
        assert path.exists(), rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, rel

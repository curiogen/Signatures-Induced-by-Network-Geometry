# Observables of the citation subsamples.
#
# CHANGE IN VERSION 1 (an analytical change, not a refactoring):
# The proxies used earlier for this dataset only (sampled triangle and
# square densities, ball growth, sampled Gromov delta, core fraction) are
# replaced by the panel of 15 observables measured on every network in the
# study, synthetic or real (netgeom/observables.py). Correlation spectra can
# only be compared between ensembles when the same observables are measured
# in the same way. The earlier functions are in the Git history (commit 728f888).
#
# Output: citation_ensemble/citation_numeric_observables.csv
#         (one row per subsample: realization, lcc_fraction, 15 observables)

import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom.workflow import measure_ensemble   # noqa: E402


if __name__ == "__main__":
    measure_ensemble("empirical_citation")
    print("Saved citation observables")

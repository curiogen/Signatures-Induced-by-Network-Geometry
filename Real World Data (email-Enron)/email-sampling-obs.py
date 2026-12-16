# -----------------------------------------------------------------------------
# Purpose of this script
# -----------------------------------------------------------------------------
#
# This script computes a consistent set of topological observables on an
# ensemble of connected subsamples extracted from a large real-world network
# (email-Enron).
#
# Each subsample is treated as one realization of the same underlying system,
# allowing ensemble-level analysis rather than single-network inference.
#
#
# Measurement philosophy
# -----------------------------------------------------------------------------
#
# The observables are chosen to capture structure at multiple scales:
#   - local structure (degree statistics, clustering),
#   - mesoscopic organization (k-core structure, communities),
#   - edge-level similarity (Jaccard overlap),
#   - global structure (path lengths, effective diameter, spectral radius)
#   - a coarse geometric signature (the four-point δ of Gromov hyperbolicity).
#
# CHANGE IN VERSION 1 (an analytical change, not a refactoring):
# The same panel of 15 observables is now measured on every network in the
# study, synthetic or real (netgeom/observables.py), all on the largest
# connected component. The earlier dataset-specific proxies (square motif
# density, ball growth rate, sampled Gromov δ) and the rule that skipped
# expensive observables above a node threshold are no longer used: a
# correlation matrix can only be compared with another one if both are built
# from the same observables measured in the same way. Every observable is
# computed for every subsample; none is missing.
#
#
# Output and downstream use
# -----------------------------------------------------------------------------
#
# email_ensemble/email_numeric_observables.csv: each row corresponds to one
# subsampled realization and each column to an observable.
#
# This table is designed for subsequent steps:
#   - correlation matrix construction,
#   - spectral decomposition,
#   - identification of dominant collective modes,
#   - comparison against the synthetic and null-model ensembles.
#
# No claims about geometry are made at this stage; this script prepares the
# empirical ensemble required for testing them.
#
# -----------------------------------------------------------------------------

import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom.workflow import measure_ensemble   # noqa: E402


def main():
    df = measure_ensemble("empirical_email")
    print("Saved", len(df), "realizations")


if __name__ == "__main__":
    main()

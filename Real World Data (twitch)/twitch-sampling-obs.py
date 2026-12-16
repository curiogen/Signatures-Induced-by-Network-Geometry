# Observables of the Twitch subsamples.
#
# CHANGE IN VERSION 1 (an analytical change, not a refactoring):
# The same panel of 15 observables is measured on every network in the study,
# synthetic or real (netgeom/observables.py), on the largest connected
# component. The earlier dataset-specific proxies (triangle density, ball
# growth, sampled Gromov delta) and the rule that replaced expensive
# observables by "computational_less_power" above 5000 nodes are no longer
# used; every observable is computed for every subsample.
#
# Output: twitch_ensemble/twitch_numeric_observables.csv

import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom.workflow import measure_ensemble   # noqa: E402


def main():
    measure_ensemble("empirical_twitch")
    print("Saved numeric observable table")


if __name__ == "__main__":
    main()

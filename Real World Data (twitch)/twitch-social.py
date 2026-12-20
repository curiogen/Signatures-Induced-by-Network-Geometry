# NOTE ON COMPUTATION:
# This script analyzes the whole Twitch DE social network (~9.5k nodes,
# ~150k edges) as one network, for reference next to the ensemble of
# 3000-node subsamples that enters the correlation analysis.
#
# Version 1: the same 15 observables as for every other network are measured
# (netgeom/observables.py). The expensive all-pairs quantities are no longer
# skipped above a node threshold: shortest-path statistics are estimated by
# breadth-first search from 200 random sources, with a fixed seed, so every
# observable is computed and the result is reproducible. The earlier
# observables that need hidden coordinates (radial stratification, boundary
# crowding) cannot be defined for a real network and are not used.
#
# The edge list is not stored in the repository; data_download.sh fetches it
# from SNAP and verifies its checksum.
#
# Output: twitch-obs/twitch-obs.csv (one row)

import sys
import logging
from pathlib import Path

import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom.design import load_config                  # noqa: E402
from netgeom.empirical import load_edgelist             # noqa: E402
from netgeom.observables import compute_observables     # noqa: E402

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

RANDOM_SEED = load_config()["seed"]


def main():
    script_dir = Path(__file__).parent
    edges_file = script_dir / "twitch" / "DE" / "musae_DE_edges.csv"

    G = load_edgelist(edges_file)
    logger.info("Twitch DE: %d nodes, %d edges in the largest component", G.number_of_nodes(), G.number_of_edges())
    obs = compute_observables(G, seed=RANDOM_SEED)
    obs["network_id"] = "DE"

    outdir = script_dir / "twitch-obs"
    outdir.mkdir(exist_ok=True)
    pd.DataFrame([obs]).to_csv(outdir / "twitch-obs.csv", index=False, float_format="%.8g")

    logger.info("Finished successfully")


if __name__ == "__main__":
    main()

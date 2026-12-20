# Correlation matrices of the observables: the Twitch subsamples and the two
# null models built from them (Erdos-Renyi and degree-preserving).
# Version 1: only the 15 shared observables, the first M = 200 realizations,
# and paths relative to this folder.

import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom.design import load_config, observables_path   # noqa: E402
from netgeom.observables import OBSERVABLES                 # noqa: E402

BASE = Path(__file__).parent
OUT_DIR = BASE / "correlations"
OUT_DIR.mkdir(exist_ok=True)
M = load_config()["ensemble_size"]

for name, out_name in [("empirical_twitch", "corr_twitch.csv"),
                       ("er_empirical_twitch", "corr_twitch_er_null.csv"),
                       ("dp_empirical_twitch", "corr_twitch_dp_null.csv")]:
    OUT_FILE = OUT_DIR / out_name

    df = pd.read_csv(observables_path(name))[OBSERVABLES].iloc[:M]

    df = df.dropna(axis=1)

    stds = df.std()
    df = df.loc[:, stds > 1e-12]

    corr = df.corr()

    corr.to_csv(OUT_FILE, float_format="%.6g")

    print(f"Saved correlation matrix to {OUT_FILE.relative_to(BASE)}")

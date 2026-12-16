# The verify-signatures analysis of 1.2 Hyperbolic/N100/verify-signatures.py applied to the Waxman
# (Euclidean) slices of 1.0 Generating Networks/1.0.1 Euclidean. The analysis
# code exists once, in the hyperbolic folder; outputs are written here.

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "waxman"]
    runpy.run_path(str(Path(__file__).resolve().parents[2] / "1.2 Hyperbolic" / "N100" / "verify-signatures.py"), run_name="__main__")

# =============================================================================
# PSO-N1000-Optimized.py — compatibility entry point
# =============================================================================
#
# This file used to hold a second, separately optimized implementation of the
# N = 1000 hyperbolic generator and its observables. Keeping two versions of the
# same model risks results that depend on which script was run, so from
# version 1 there is a single implementation:
#
#   model        PSO-N100.py   (class PSOInspiredHyperbolicGraph)
#   N = 1000     PSO-N1000.py  (imports the class above)
#
# The generator evaluates all node pairs with numpy arrays, which is fast
# enough at N = 1000 without the angular-bucket and pruning tricks of the
# earlier optimized version. Running this file runs PSO-N1000.py.
#
# The earlier version is preserved in the Git history (commit 728f888).
# =============================================================================

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "PSO-N1000.py"), run_name="__main__")

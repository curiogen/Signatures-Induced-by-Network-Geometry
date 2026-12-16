# ============================================================================
# PSO HYPERBOLIC RANDOM GRAPH MODEL AT N = 1000 (FINITE-SIZE CHECK)
# ============================================================================
#
# PURPOSE AND SCOPE
# -----------------
# This script generates the N = 1000 ensemble of the study. It uses exactly the
# same model as PSO-N100.py (the class PSOInspiredHyperbolicGraph is imported
# from there, so the two scripts cannot drift apart) and the reference
# parameters T = 0.5, k = 6, gamma = 2.5. Its purpose is to check whether the
# correlation structure found at N = 100 changes with network size.
#
# The model is a static snapshot of the growth-based Popularity–Similarity
# Optimization (PSO) model: it constructs each graph from the final hyperbolic
# coordinates, preserving the geometric principles of PSO.
#
#
# MODEL (corrected in version 1)
# ------------------------------
# 1. Nodes are embedded in the hyperbolic disk H² (curvature −1).
#    - Radial coordinate r_i encodes popularity (central nodes are more popular).
#    - Angular coordinate θ_i encodes similarity (uniform on the circle).
#
# 2. Radial coordinates follow the PSO rule with popularity fading:
#
#       r_i = β · 2 ln(i) + (1 − β) · 2 ln(N),     β = 1/(γ − 1),
#
#    where i = 1..N is the birth order.
#    (The earlier version used r_i = β·R + (1−β)·R·(t_i/N) with random birth
#    times and β = 1 − 2/(γ − 1).)
#
# 3. The disk radius R is calibrated numerically so that the expected mean
#    degree equals k (netgeom.models.calibrate_hyperbolic_R).
#    (The earlier heuristic R = 2·ln(N/(k·π)) did not reach the target degree.)
#
# 4. Edges are sampled independently for each unordered node pair (i, j) using
#    a Fermi–Dirac connection probability:
#
#       p_ij = 1 / (1 + exp[(d_ij − R) / (2T)])
#
#    where d_ij is the exact hyperbolic distance (no large-radius approximation).
#
#
# COMPUTATIONAL COMPLEXITY
# ------------------------
# Every unordered node pair (i, j) is evaluated, so generation is O(N²).
# This choice is INTENTIONAL: no angular cutoffs, rejection sampling or
# importance sampling are used, and no probability mass is discarded. The pairs
# are evaluated as numpy arrays rather than in a Python loop, which is the
# only "optimization" needed at N = 1000 (see PSO-N1000-Optimized.py).
#
# The main runtime cost is the observables, not the graph generation.
#
#
# OBSERVABLES
# -----------
# The same 15 observables as for every other network in the study
# (netgeom/observables.py), measured on the largest connected component.
# The earlier betweenness/closeness, Ricci-curvature proxy and sampled square
# motifs were replaced by this shared panel; see docs/CHANGES.md.
#
#
# PARAMETERS AND OUTPUT
# ---------------------
# Parameters are read from config/experiment.yaml (size_check: N, M).
# The earlier grid around (N, T, k, γ) = (1000, 0.4, 8, 2.7) is not part of
# the current analysis; a configuration can be added to the YAML file.
#
# Output (N1000/N1000_T0.5_k6_gamma2.5/):
#   * networks.npz, observables.csv, correlation_matrix.csv
#
# ============================================================================

import importlib.util
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom.design import ensembles, load_config   # noqa: E402

# The N = 100 script holds the model; load it as a module (its file name has a hyphen).
_spec = importlib.util.spec_from_file_location("pso_n100", HERE / "PSO-N100.py")
pso_n100 = importlib.util.module_from_spec(_spec)
sys.modules["pso_n100"] = pso_n100          # so that worker processes can unpickle the model
_spec.loader.exec_module(pso_n100)

PSOInspiredHyperbolicGraph = pso_n100.PSOInspiredHyperbolicGraph
generate_and_analyze_slice = pso_n100.generate_and_analyze_slice

CFG = load_config()


def main():
    N = CFG["size_check"]["N"]
    slices = [e["name"] for e in ensembles() if e["model"] == "hyperbolic" and e["params"]["N"] == N]
    with Pool() as pool:
        for name in slices:
            print(f"Generating base configuration at N = {N}: {name}")
            generate_and_analyze_slice(name, pool)
    print("\nAll configurations complete.")


if __name__ == "__main__":
    main()

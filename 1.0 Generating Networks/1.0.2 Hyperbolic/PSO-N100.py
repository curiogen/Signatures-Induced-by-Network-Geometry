# This script generates ensembles of synthetic networks embedded in
# hyperbolic space using a model inspired by the PSO (Popularity–Similarity
# Optimization) framework.
#
# What this model is (and is not):
# - The model follows the geometry of PSO (Papadopoulos et al., Nature 2012),
#   but it does NOT simulate the growing PSO process where nodes attach
#   sequentially.
# - Instead, all nodes are placed at the positions they would have once the
#   last node has arrived, and edges are added afterward based on distances
#   in hyperbolic space.
# - For this reason, the model should be understood as a static snapshot of
#   PSO geometry, not a full PSO growth model.
#
# How nodes are placed in hyperbolic space (corrected in version 1):
# - Nodes are numbered by birth order i = 1, ..., N (node 1 is the oldest).
# - Each node gets a random angular coordinate θ_i, representing similarity.
# - Radial coordinates represent popularity. With popularity fading, the
#   radius of node i after the last node has arrived is
#
#       r_i = β · 2 ln(i) + (1 − β) · 2 ln(N),
#
#   so older nodes sit closer to the centre and become hubs.
# - β is set by the target degree exponent γ through γ = 1 + 1/β,
#   i.e. β = 1/(γ − 1). (The earlier version used β = 1 − 2/(γ − 1), set β = 0
#   for γ ≤ 2, and let radii grow linearly with birth time; that made most
#   nodes isolated. See docs/CHANGES.md.)
#
# How edges are formed:
# - Every pair of nodes is linked independently with the Fermi–Dirac
#   probability p(d) = 1 / (1 + exp((d − R) / (2T))), where d is the exact
#   hyperbolic distance between the two nodes and T is the temperature.
# - Lower temperature gives stronger clustering; higher temperature weakens
#   geometric effects.
# - The radius R is calibrated so that the expected mean degree equals the
#   target k. (In the earlier version k was stored but never used.)
#
# What the code actually does:
# - For the base parameter set (N, T, k, γ) = (100, 0.5, 6, 2.5) the code
#   generates 1000 independent network realizations (the first 200 are used
#   in the spectral analysis, all 1000 in the ensemble-size check).
# - Then one parameter at a time is varied (N, T, k or γ), and an ensemble
#   of 200 networks is generated for each variation.
# - All parameters come from config/experiment.yaml; the N = 1000 size check
#   is done by PSO-N1000.py with the same model.
#
# What is measured on each network:
# - The same 15 observables are measured on every network in the study,
#   synthetic or real (netgeom/observables.py): degree statistics, clustering,
#   communities, path lengths, the spectral radius and the four-point δ.
# - They are measured on the largest connected component.
# - The earlier observables that read the hidden coordinates (radial
#   stratification, boundary crowding) are no longer used: a real network has
#   no known coordinates, so they cannot be compared across networks.
#
# Output (one folder per parameter slice, e.g. N100/N100_T0.5_k6_gamma2.5/):
#   * networks.npz            the generated networks (not version-controlled)
#   * observables.csv         raw observable values across all realizations
#   * correlation_matrix.csv  correlation matrix between observables
#
# Reproducibility:
# - Realization i of a slice has its own random stream (netgeom/design.py), so
#   each network can be regenerated on its own.

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import networkx as nx

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "netgeom").is_dir())
sys.path.insert(0, str(ROOT))

from netgeom import models                                                   # noqa: E402
from netgeom.design import ensembles, load_config, networks_path            # noqa: E402
from netgeom.design import realization_rngs                                   # noqa: E402
from netgeom.workflow import save_graphs                                      # noqa: E402
from netgeom.workflow import measure_ensemble, record_generation, write_correlation  # noqa: E402

CFG = load_config()


class PSOInspiredHyperbolicGraph:
    """
    Static hyperbolic random graph with PSO geometry.

    Model Definition:
    - This is a static construction, not a sequential growth process.
    - Node i (birth order) has radius r_i = β·2 ln i + (1−β)·2 ln N and a
      uniformly random angle.
    - Edges are formed independently with the Fermi–Dirac probability of the
      hyperbolic distance between final coordinates.
    - This acts as a static snapshot of the canonical growing PSO model.
    """

    def __init__(self, N, T, k, gamma, R=None):
        """
        Initialize model parameters.

        Parameters:
        - N: Number of nodes.
        - T: Temperature (controls clustering via connection probability).
        - k: Target average degree. The disk radius R is calibrated so that the
             expected mean degree equals k.
        - gamma: Target power-law exponent of the degree distribution.
        - R: Disk radius; computed from (N, T, k, gamma) if not given.
        """
        self.N = N
        self.T = T
        self.k = k
        self.gamma = gamma

        # Popularity-fading parameter β from γ = 1 + 1/β (valid for γ ≥ 2)
        self.beta = models.pso_beta(gamma)

        # Radius at which the connection probability is 1/2, calibrated to k
        self.R = R if R is not None else models.calibrate_hyperbolic_R(N, T, k, gamma)

        # Store node attributes
        self.radii = None
        self.angles = None

    def generate(self, rng):
        """
        Generate one realization of the PSO snapshot.

        Procedure:
        1. Compute the final radial positions from birth order.
        2. Sample all angles.
        3. Link every pair with the Fermi–Dirac probability of their distance.

        Parameters:
        - rng: numpy random Generator of this realization (netgeom/design.py)

        Returns:
        - G: NetworkX graph
        - node_attrs: dict containing the coordinates
        """
        # 1. Radial coordinates: older nodes (small i) are more central
        self.radii = models.hyperbolic_radii(self.N, self.gamma)

        # 2. Assign angular coordinates uniformly in [0, 2π)
        self.angles = rng.uniform(0.0, 2.0 * np.pi, self.N)

        # 3. Connect nodes based on hyperbolic distance.
        # All pairs (i < j) are handled at once; drawing one uniform number per pair
        # in this order is the same as looping over i and j > i.
        iu, ju = np.triu_indices(self.N, 1)
        d_ij = self._hyperbolic_distance(self.radii[iu], self.angles[iu], self.radii[ju], self.angles[ju])
        p_ij = models.fermi_dirac(d_ij, self.R, self.T)
        keep = rng.random(len(iu)) < p_ij

        G = nx.Graph()
        G.add_nodes_from(range(self.N))
        G.add_edges_from(zip(iu[keep].tolist(), ju[keep].tolist()))

        node_attrs = {'radius': self.radii, 'angle': self.angles}
        return G, node_attrs

    def _hyperbolic_distance(self, r1, theta1, r2, theta2):
        """
        Exact distance in the hyperbolic plane (curvature −1):

        d = arcosh(cosh r1 · cosh r2 − sinh r1 · sinh r2 · cos Δθ)
        """
        delta_theta = np.pi - np.abs(np.pi - np.abs(theta1 - theta2))
        return models.hyperbolic_distance(r1, r2, delta_theta)


def _one_network(args):
    model, ensemble_id, i = args
    G, _ = model.generate(realization_rngs(ensemble_id, i)[0])
    return G


def generate_and_analyze_slice(name, pool):
    """
    Generate the network ensemble of one parameter slice and compute observables.

    Outputs (in the slice folder):
    - networks.npz: the generated networks
    - observables.csv: raw values (measured on the stored networks)
    - correlation_matrix.csv: Pearson correlations
    """
    e = next(x for x in ensembles() if x["name"] == name)
    p = e["params"]
    pso_model = PSOInspiredHyperbolicGraph(p["N"], p["T"], p["k"], p["gamma"])

    graphs = pool.map(_one_network, [(pso_model, e["id"], i) for i in range(e["M"])], chunksize=8)
    out = networks_path(name)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_graphs(out, graphs)
    record_generation(name, graphs, {"R": pso_model.R, "beta": pso_model.beta})

    measure_ensemble(name, pool)
    write_correlation(name)
    print(f"  Saved to {out.parent.relative_to(ROOT)}")


def main(selected):
    """
    Main experimental pipeline:
    1. Generate base parameter slice
    2. Generate parameter variations (one parameter at a time)
    3. Compute observables and correlations for each slice
    """
    size_check_N = CFG["size_check"]["N"]
    slices = [e["name"] for e in ensembles()
              if e["model"] == "hyperbolic" and e["params"]["N"] != size_check_N
              and (not selected or e["name"] in selected)]

    print("=" * 60)
    print("PSO Hyperbolic Network Generation and Analysis")
    print("=" * 60)
    with Pool() as pool:
        for n, name in enumerate(slices, 1):
            print(f"\n[{n}/{len(slices)}] {name}")
            generate_and_analyze_slice(name, pool)

    print("\n" + "=" * 60)
    print("All parameter slices completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main(sys.argv[1:])

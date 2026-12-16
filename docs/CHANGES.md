# Changes in the corrected analysis (Version 0.9 working draft, to become Version 1.0.0)

This version corrects the analysis first published in this repository in January 2026 (last earlier
commit: `728f888`). The corrections are made inside the original scripts, which keep their names, folders and
procedural structure. Code that is shared by many scripts (the network models, the observables, the spectral
statistics and the random seeds) is defined once, in `netgeom/`, so that every script measures the same thing
in the same way.

The earlier versions of all files remain in the Git history, for example:

```bash
git show 728f888:"1.0 Generating Networks/1.0.2 Hyperbolic/PSO-N100.py"
git checkout 728f888 -- "Real World Data (citation)/citation_subsamples"     # the 20 earlier subsamples
```

## Analytical changes

These change what is computed, not only how. Results of version 0 and version 1 are therefore not directly
comparable.

### 1. Corrected hyperbolic network generator (`1.0.2 Hyperbolic/PSO-N100.py`, `PSO-N1000.py`)

| | Version 0 | Version 1 | Effect |
|---|---|---|---|
| Radial coordinates | `r = β·T_total + (1 − β)·t_birth` with random birth times and `T_total = N`: radii grow linearly with time and reach values of order N | `r_i = β·2 ln i + (1 − β)·2 ln N` for birth order i: the PSO profile with popularity fading | version 0 graphs had mean degree 0.45–1.92 instead of 4–8 and 80–90 % isolated nodes |
| Exponent β | `β = 1 − 2/(γ − 1)`, and β = 0 for γ ≤ 2 (β = −1/3 at γ = 2.5; β = 0 at both γ = 2 and γ = 3) | `β = 1/(γ − 1)` (γ = 1 + 1/β) | the γ = 2 and γ = 3 slices were the same model |
| Mean degree k | stored but not used | disk radius R calibrated so that the expected mean degree equals k | the k = 4 and k = 8 slices were the same model as the reference |
| Hyperbolic distance | exact (N100), large-radius approximation (N1000) | exact everywhere | — |
| Parameters, ensemble size | N100: 30 networks per slice; N1000: a separate grid around (1000, 0.4, 8, 2.7) | 200 networks per slice (1000 at the reference); N = 1000 at the reference parameters (finite-size check) | see 4 |

`PSO-N1000-Optimized.py` held a second implementation of the N = 1000 model. It is now a documented entry point
that runs `PSO-N1000.py`, which imports the model class from `PSO-N100.py`: one model, one implementation.

### 2. Standardized observable panel (all networks)

| | Version 0 | Version 1 |
|---|---|---|
| Definitions | different code, and partly different definitions, for the hyperbolic slices, citation, e-mail and Twitch | one module (`netgeom/observables.py`), the same 15 observables for every network, measured on the largest connected component |
| Coordinate-based observables | `radial_strat`, `boundary_crowd` read the hidden node coordinates (and in fact randomly sampled birth radii) | removed: a real network has no known coordinates; every observable is a function of the graph alone |
| Sampled estimators | square counts scaled from 50-node samples (identically zero at N = 200); Gromov δ without sorting the pair sums; ball-growth fit falling back to 1.0; Ricci-curvature proxy | standard four-point δ with sorted pair sums; path statistics by breadth-first search from 200 random sources; all seeded |
| Skipped values | above 5000 nodes, expensive observables were replaced by the string `computational_less_power` or NaN | nothing is skipped |
| Constant or missing columns | replaced by zero correlation plus diagonal jitter | an observable that is constant or missing in > 5 % of any ensemble is removed from every ensemble and reported (none was, in the final run) |
| Metadata | the Twitch `realization_id` index entered the correlation matrix as an observable | only observables enter |

### 3. Breadth-first subsampling of the empirical networks (replaces k-core sampling)

| | Version 0 | Version 1 |
|---|---|---|
| Citation, e-mail | restrict the network to its 5-core, then breadth-first samples of 3000 nodes inside the core | breadth-first samples of 3000 nodes from the whole largest connected component |
| Twitch | 3000 nodes drawn uniformly at random; largest component kept if ≥ 90 % of the nodes | as above |
| Number of subsamples | 20 | 200 (the same M as the synthetic ensembles) |
| Seeds | one global `np.random.seed(42)` | one random stream per subsample |
| Storage | 60 edge-list files in the repository | regenerated exactly from the seeds (`*_subsamples/subsamples.npz`, not version-controlled) |

The k-core removes every node of degree < 5 and its links, which shifts degree, clustering and path statistics
in a way that no synthetic ensemble shares; uniform node sampling thins every neighbourhood. One procedure for all
three datasets makes them comparable with each other. The overlap between subsamples is reported
(`1.3 Validation/subsample_overlap.py`).

### 4. Ensemble size, uncertainty and baselines

- 200 realizations per ensemble instead of 30 (synthetic) or 20 (empirical), with p = 15 observables. Smaller
  ensembles inflate λ₁/p; `1.3 Validation/convergence.py` measures by how much (about 11 % at M = 30).
- λ₁/p with a BCa bootstrap 95 % interval and a column-shuffle null (`1.3 Validation/spectral_analysis.py`).
- Every comparison between slices is judged against the difference between two ensembles with identical
  parameters, instead of fixed thresholds (0.15, 0.2, 0.7, 0.85) (`1.2 Hyperbolic/N100/*`, `1.3 Validation/stability.py`).

### 5. Null models and a Euclidean control (new)

- `1.0.3 Null Models/er_null.py`, `dp_null.py`: an Erdős–Rényi graph with the same number of nodes and edges, and a
  degree-preserving randomization (10 double-edge swaps per edge), for every network in the study.
- `1.0.1 Euclidean/Waxman100.py` (empty in version 0): the Waxman model at the same sizes and mean degrees, with three
  distance scales; analysed by the same scripts (`1.1 Euclidean/N100/`).
- `verify-signatures.py`, `interpretation.py` and `global-check.py` now report whether the nulls reproduce the
  leading mode. In the final run they do for 17 of the 18 configurations, so a concentrated leading mode is not by
  itself evidence for a geometry.

## Corrections of errors in the code

| File | Problem | Fix |
|---|---|---|
| `global-check.py` | took the eigenvector of the *smallest* eigenvalue as the leading one (`eigh` returns ascending order); read Twitch from `twitch_correlations/`, which is never written, so Twitch was left out | leading eigenvector = largest eigenvalue; all datasets included |
| `1.2 Hyperbolic/N100/*.py` | spectra computed with diagonal jitter, SVD fallbacks and, in `comparisions.py`, an all-zero fallback; slices that failed were skipped | `numpy.linalg.eigh` on the correlation matrix (always stable for a symmetric positive semi-definite matrix); nothing skipped |
| `plots.py`, `top-obs.py` | the two scripts held the same code and drew the same plots | `plots.py` draws the plots; `top-obs.py` writes the ranking of observables in the leading mode, with the nulls alongside |
| `Real World Data (email-Enron)/email.py` | a script named `email.py` hides the standard-library module `email`, which networkx imports, so scripts run from that folder failed | renamed `email_load.py` |
| all real-data scripts | paths relative to the current working directory | paths relative to each script's folder |

## Interpretations that no longer hold

The README of version 0 explained eigenvalue and SVD non-convergence and the need for regularization as "a signature
of strong geometric constraint". A correlation matrix is symmetric and positive semi-definite, and its eigenvalues
always converge; near-zero eigenvalues mean that some observables are nearly linear combinations of others, which
is a property of the observable set. The verdict "robust hyperbolic collective signature detected" and the list of
signature observables were obtained with the generator errors above and without null models; they are superseded
by the results summarized in `README.md`.

## Scope

- `Real World Data (twitter)/twitter_combined.txt` is not used by any script and is outside the scope of the current
  analysis. It is left unchanged.
- The Twitch edge list is not stored in the repository; `data_download.sh` fetches it from SNAP and verifies its
  checksum, together with the two stored SNAP files.

## Repository additions

`netgeom/` (shared definitions), `config/experiment.yaml` (every parameter and the master seed), `tests/`,
`1.0.3 Null Models/`, `1.1 Euclidean/`, `1.3 Validation/` (spectra, checks, checksums), `2.0 Figures/` (individual
panels, assembled figures, source data), `run_all.sh`, `data_download.sh`, `environment.yml`, `docs/`, and draft
`CITATION.cff` and `.zenodo.json` (authors, licence and DOI to be confirmed before any release).

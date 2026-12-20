# Changes

## Version 1.0.0 (20 December 2026)

DOI: https://doi.org/10.5281/zenodo.25464303

Revision of the analysis first published in January 2026 (commit `728f888`). Folders and scripts keep their
names and roles. Results of the two versions are not directly comparable, because three changes alter what is
computed:

- **Hyperbolic generator.** Radial coordinates follow the popularity–similarity profile
  r_i = β·2 ln i + (1 − β)·2 ln N with β = 1/(γ − 1), and the disk radius is calibrated to the target mean degree.
- **Observables.** One panel of 15 observables, computed in the same way on the largest connected component of
  every network. Observables based on hidden node coordinates were removed.
- **Real networks.** 200 breadth-first subsamples of 3000 nodes from the largest connected component of each
  network, replacing sampling within the 5-core (citation, e-mail) and uniform node sampling (Twitch).

Added:

- A Euclidean (Waxman) control, and Erdős–Rényi and degree-preserving randomizations of every network.
- 200 realizations per ensemble, bootstrap intervals, shuffled-column controls, and same-parameter baselines for
  comparisons between parameter settings.
- Parameters and seeds in `config/experiment.yaml`, shared definitions in `netgeom/`, tests, figure scripts, and
  checksums of all results.

Corrected:

- `global-check.py` takes the eigenvector of the largest eigenvalue and includes Twitch.
- `Real World Data (email-Enron)/email.py` is renamed `email_load.py`, because it shadowed Python's `email` module.

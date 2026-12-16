# Reproducibility

Every result in this repository can be regenerated from the raw data with the scripts below. All parameters and
the master random seed are in [`config/experiment.yaml`](../config/experiment.yaml).

## Requirements

Python 3.12 with NumPy, SciPy, pandas, NetworkX, Matplotlib, PyYAML and pytest. The tested versions are listed in
[`environment.yml`](../environment.yml).

```bash
mamba env create -f environment.yml      # or: conda env create -f environment.yml
mamba activate netgeom
python -m pytest -q tests
```

## Running the analysis

```bash
./run_all.sh             # everything: about 50 minutes on a 10-core laptop
./run_all.sh compute     # tests, data, networks, observables, spectra, checks
./run_all.sh analysis    # exploratory scripts and figures, from the saved observables
./run_all.sh figures     # figures only, from the saved results
```

Set `PYTHON` to choose the interpreter. `run_all.sh` runs the steps below in order; each command is run from the
folder given.

| Step | Folder | Command | Output |
|---|---|---|---|
| 0 | repository root | `bash data_download.sh` | Twitch edge list from SNAP; checksums of all three networks verified |
| 1 | `1.0 Generating Networks/1.0.2 Hyperbolic/` | `python PSO-N100.py`, `python PSO-N1000.py` | hyperbolic ensembles and their observables |
| 2 | `1.0 Generating Networks/1.0.1 Euclidean/` | `python Waxman100.py` | Waxman ensembles and their observables |
| 3 | `Real World Data (…)/` | `citation_subsampling.py`, `email-sub-sampling.py`, `twitch-sub-sampling.py` | breadth-first subsamples |
| 4 | `Real World Data (…)/` | `citation_observables.py`, `email-sampling-obs.py`, `twitch-sampling-obs.py` | observables of the subsamples |
| 5 | `1.0 Generating Networks/1.0.3 Null Models/` | `python er_null.py`, `python dp_null.py` | Erdős–Rényi and degree-preserving randomizations |
| 6 | `1.3 Validation/` | `python spectral_analysis.py` | spectra, bootstrap intervals, shuffled controls |
| 7 | `1.3 Validation/` | `python run_validation.py` | convergence, stability, redundancy, model and null distances, subsample overlap |
| 8 | `1.3 Validation/` | `python summary_numbers.py`, `python checksums.py` | numbers quoted in the article; checksums of all results |
| 9 | repository root | `python "2.0 Figures/scripts/make_individual.py"`, `python "2.0 Figures/assembly/assemble_figures.py"` | figure panels with source data; assembled figures |

The generating and null-model scripts accept ensemble names, for example `python PSO-N100.py hyperbolic_ref`.
Steps 1–5 use all processor cores.

## Determinism

Every random number derives from the master seed. A rerun on the same software versions reproduces every result
file exactly; compare `1.3 Validation/results/results_checksums.tsv` before and after. Other versions of NumPy or
NetworkX may change individual networks.

## Data

| Network | Source | Location |
|---|---|---|
| arXiv HEP-PH citations | [SNAP cit-HepPh](https://snap.stanford.edu/data/cit-HepPh.html) | `Real World Data (citation)/cit-HepPh.txt` |
| Enron e-mail | [SNAP email-Enron](https://snap.stanford.edu/data/email-Enron.html) | `Real World Data (email-Enron)/email-Enron.txt` |
| Twitch users, Germany | [SNAP twitch](https://snap.stanford.edu/data/twitch-social-networks.html) (DE) | downloaded by `data_download.sh` |

`Real World Data (twitter)/` is not used by the current analysis.

## Repository layout

| Location | Contents |
|---|---|
| `netgeom/` | shared definitions: models, observables, spectral statistics, seeds, file locations |
| `config/experiment.yaml` | parameters and master seed |
| `1.0 Generating Networks/` | hyperbolic, Waxman and null-model generators; one folder per ensemble |
| `Real World Data (…)/` | loading, subsampling, observables and exploratory analysis of each network |
| `1.2 Hyperbolic/N100/`, `1.1 Euclidean/N100/` | parameter slices compared with same-parameter baselines |
| `1.3 Validation/` | spectra and statistical checks; results in `1.3 Validation/results/` |
| `global-check.py` | comparison across real networks, their randomizations and the models |
| `2.0 Figures/` | figure scripts, panels, assembled figures, source data and `FIGURES.md` |
| `tests/` | tests of the models, observables, spectral statistics and saved results |

Each ensemble folder holds `observables.csv` (one row per network) and `correlation_matrix.csv`; these, the
generation log, all result tables and the figures are under version control. Generated networks (`*.npz`) are
not: they are regenerated exactly from their seeds.

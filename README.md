# Signatures Induced by Network Geometry

**Can the collective behaviour of network observables reveal the geometry that generated a network?**

Each network in an ensemble is described by 15 structural observables, and the study analyses the correlation
matrix of these observables and its eigenvalue spectrum. Ensembles of hyperbolic (popularity–similarity) and
Euclidean (Waxman) random graphs are compared with Erdős–Rényi and degree-preserving randomizations of the same
networks, and with subsamples of three real networks from the Stanford Large Network Dataset Collection.

## Authors

Aaryan Singh (Jaypee University of Information Technology, Solan, India) and Arvind Iyer (Princess Margaret
Cancer Centre, University Health Network, Toronto, Canada; corresponding author).

This work was conducted independently through the CurioGen research mentorship initiative. Institutional
affiliations are provided for identification purposes only.

## Repository

| Folder | Contents |
|---|---|
| `1.0 Generating Networks/` | hyperbolic and Waxman generators, null models |
| `Real World Data (…)/` | subsampling and analysis of the real networks |
| `1.1 Euclidean/`, `1.2 Hyperbolic/` | comparisons between parameter settings |
| `1.3 Validation/` | spectra and statistical checks, with their results |
| `2.0 Figures/` | figure scripts, figures and their source data |
| `netgeom/` | definitions shared by the scripts |

## Reproducing the results

```bash
conda env create -f environment.yml
conda activate netgeom
./run_all.sh            # all results and figures (about 50 minutes on 10 cores)
./run_all.sh figures    # figures only, from the saved results
```

All parameters and the random seed are in `config/experiment.yaml`. `1.3 Validation/results/results_checksums.tsv`
lists the checksums of every result file.

## Licence

Original code: MIT ([`LICENSE`](LICENSE)). Original figures: CC BY 4.0
([`LICENSE-CC-BY-4.0.txt`](LICENSE-CC-BY-4.0.txt)). Third-party input networks are not covered and are not in the
Zenodo archive; `bash data_download.sh` fetches them from SNAP and verifies their checksums. Details:
[`LICENSES.md`](LICENSES.md).

## Version

1.0.0, released 20 December 2026. DOI: [10.5281/zenodo.25464303](https://doi.org/10.5281/zenodo.25464303) (one record for the article and the
research materials). Article and website: <https://curiogen.github.io/Beyond-Local-Statistics/>. Changes from the
January 2026 version: [`CHANGES.md`](CHANGES.md). Citation metadata: [`CITATION.cff`](CITATION.cff).

#!/usr/bin/env bash
# Reproduce the whole study, from the raw data to the figures.
#
#   ./run_all.sh            everything (about 40 minutes on a 10-core laptop)
#   ./run_all.sh compute    only the computation (networks, observables, spectra, checks)
#   ./run_all.sh analysis   only the analysis scripts of 1.1/1.2, the real-data
#                           quick looks and the figures, from the saved observables
#   ./run_all.sh figures    only the figures, from the saved results
#
# Set PYTHON to choose the interpreter (default: python).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
mkdir -p logs
step() { echo; echo "== $1"; }
run() { (cd "$(dirname "$1")" && $PY "$(basename "$1")" "${@:2}"); }   # scripts run from their own folder

HYP="1.0 Generating Networks/1.0.2 Hyperbolic"
EUC="1.0 Generating Networks/1.0.1 Euclidean"
NUL="1.0 Generating Networks/1.0.3 Null Models"
CIT="Real World Data (citation)"
EML="Real World Data (email-Enron)"
TWI="Real World Data (twitch)"
VAL="1.3 Validation"

MODE=${1:-all}

if [ "$MODE" = "all" ] || [ "$MODE" = "compute" ]; then
  step "tests";                          $PY -m pytest -q tests
  step "data: download and verify";      bash data_download.sh
  step "hyperbolic networks (N = 50-200)"; run "$HYP/PSO-N100.py"         | tee logs/01_hyperbolic.log
  step "hyperbolic networks (N = 1000)";   run "$HYP/PSO-N1000.py"        | tee -a logs/01_hyperbolic.log
  step "Waxman networks";                run "$EUC/Waxman100.py"          | tee logs/01_waxman.log
  step "empirical subsamples";           run "$CIT/citation_subsampling.py" | tee logs/01_empirical.log
                                         run "$EML/email-sub-sampling.py"   | tee -a logs/01_empirical.log
                                         run "$TWI/twitch-sub-sampling.py"  | tee -a logs/01_empirical.log
  step "empirical observables";          run "$CIT/citation_observables.py"
                                         run "$EML/email-sampling-obs.py"
                                         run "$TWI/twitch-sampling-obs.py"
  step "null models";                    run "$NUL/er_null.py"            | tee logs/01_nulls.log
                                         run "$NUL/dp_null.py"            | tee -a logs/01_nulls.log
  step "spectra of every ensemble";      run "$VAL/spectral_analysis.py"  | tee logs/03_spectral.log
  step "validation checks";              run "$VAL/run_validation.py"     | tee logs/04_validation.log
  step "numbers quoted in the article";  run "$VAL/summary_numbers.py"
  step "checksums";                      run "$VAL/checksums.py"
fi
[ "$MODE" = "compute" ] && exit 0

if [ "$MODE" = "all" ] || [ "$MODE" = "analysis" ]; then
  step "real-data correlation matrices and quick looks"
  for s in citation_correlations.py citation_eigenspectrum.py citation_spectral_analysis.py citation-diagnostic.py citation_plots.py; do run "$CIT/$s"; done
  for s in email-sampling-corr.py email-sampling-eigen.py email-checking.py email-diagnostic-check.py email-plots.py; do run "$EML/$s"; done
  for s in twitch-sampling-corr.py twitch-sampling-eigen.py twitch-checking.py twitch-plots.py; do run "$TWI/$s"; done
  step "parameter-slice analysis (hyperbolic, Euclidean)"
  for d in "1.2 Hyperbolic/N100" "1.1 Euclidean/N100"; do
    for s in comparisions.py interpretation.py top-obs.py verify-signatures.py plots.py; do
      if [ -f "$d/$s" ]; then run "$d/$s"; fi
    done
  done
  step "cross-network comparison";       $PY global-check.py
fi

step "figures: individual panels";       $PY "2.0 Figures/scripts/make_individual.py"
step "figures: assembled figures";       $PY "2.0 Figures/assembly/assemble_figures.py"

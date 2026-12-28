#!/usr/bin/env bash
# Run in a checkout with the hospital inputs and archived controls. Resume native shards by ID.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../.."
export PYTHONPATH=code/src:code/scripts/hospital_forecast_v2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
py=${PYTHON:-.venv/bin/python}
gpu=${CHRONOS_PYTHON:-$HOME/fm-envs/chronos3/bin/python}
stage=${1:-all}
cpu_run() { "$py" -u "$here/$1.py" "${@:2}"; }
gpu_run() { "$gpu" -u "$here/$1.py" "${@:2}"; }
case "$stage" in
  all|cpu|gpu|scores|pack) ;;
  *) echo "Use all, cpu, gpu, scores or pack" >&2; exit 2 ;;
esac
if [[ $stage == all || $stage == cpu ]]; then
    cpu_run rebuild
    cpu_run audit
    cpu_run physics
    cpu_run weather_match
    cpu_run fitted
    # The five simple rules are rerun over all horizons during the lead-one job.
    for d in 1 2 7 14; do cpu_run classic --leads "$d"; done
fi
if [[ $stage == all || $stage == gpu ]]; then
    for kind in slots max partial0 partial1; do gpu_run native "$kind"; done
    for part in 0 1; do gpu_run extend "$part"; done
    gpu_run repeatability
    cpu_run extend combine
fi
if [[ $stage == all || $stage == scores ]]; then
    for script in benchmark decisions heat chronological peaks portfolio; do cpu_run "$script"; done
fi
if [[ $stage == all || $stage == scores || $stage == pack ]]; then
    cpu_run evidence
fi

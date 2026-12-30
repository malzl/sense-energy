#!/usr/bin/env bash
# All tables and figures of part three from the finished runs. CPU only. Steps without shared input run together.
set -eu
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
LOG=$(mktemp -d)
together() {
  local s ids=()
  for s in "$@"; do
    nice -n 10 .venv/bin/python -W ignore code/scripts/hospital_extremes/$s.py > "$LOG/$s.txt" 2>&1 & ids+=("$!:$s")
  done
  for s in "${ids[@]}"; do wait "${s%%:*}" || { echo "FAILED ${s#*:}"; tail -5 "$LOG/${s#*:}.txt"; exit 1; }; done
}
together sites response
together extreme_days record_heat place_and_site scenario_results irradiance annual summer_2026 power_2026 summers attribution new_hospital
nice -n 10 .venv/bin/python -W ignore results/experiments/clinical_review/profiles/scenarios/figures/panels.py
echo "logs in $LOG"

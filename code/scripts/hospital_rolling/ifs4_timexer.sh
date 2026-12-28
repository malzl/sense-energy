#!/usr/bin/env bash
set -eu
umask 077
card=$1 style=$2 deadline=$3
[[ "$card" == 0 || "$card" == 1 ]] || exit 2
root=$(cd "$(dirname "$0")/../../.." && pwd)
export CUDA_VISIBLE_DEVICES="$card" GUARD_CARDS="$card" SENSE_TIMEXER_LANE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
exec bash "$HOME/site-agent/scripts/gpu_guarded.sh" "sense_hospital_ifs4_time_$card" \
    "flock /tmp/card$card.lane2 bash $HOME/site-agent/scripts/gpu_wait_free.sh $card 12000 -- $root/.venv/bin/python -u $root/code/scripts/hospital_rolling/ifs4_timexer.py $style $deadline"

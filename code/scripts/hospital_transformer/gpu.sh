#!/usr/bin/env bash
# One GPU task in a card's second slot, beside the job that holds the first.
#   gpu.sh <card> <name> <script.py> <arguments>
# Normal priority: at nice 19 the step is nine times slower on this loaded host.
# Waits for free memory and gives way to other users, as every job on this host does.
set -eu
card=$1 name=$2
shift 2
root=$(cd "$(dirname "$0")/../../.." && pwd)
export CUDA_VISIBLE_DEVICES="$card" GUARD_CARDS="$card"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec bash "$HOME/site-agent/scripts/gpu_guarded.sh" "$name" \
    "flock /tmp/card$card.lane2 bash $HOME/site-agent/scripts/gpu_wait_free.sh $card 12000 -- $root/.venv/bin/python -u $root/code/scripts/hospital_transformer/$*"

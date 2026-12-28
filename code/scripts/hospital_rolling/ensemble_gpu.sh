#!/usr/bin/env bash
set -eu
umask 077
card=$1
[[ "$card" == 0 || "$card" == 1 ]] || exit 2
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
export CUDA_VISIBLE_DEVICES="$card" GUARD_CARDS="$card" HF_HUB_OFFLINE=1 SENSE_PATH_LANE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
if [[ "${2:-}" == lane ]]; then
    exec "$HOME/fm-envs/chronos3/bin/python" -u code/scripts/hospital_rolling/ensemble_gpu.py
fi
printf -v cmd 'flock /tmp/card%s.lane bash %q %s lane' "$card" "$root/code/scripts/hospital_rolling/ensemble_gpu.sh" "$card"
exec bash "$HOME/site-agent/scripts/gpu_guarded.sh" "sense_hospital_paths_$card" "$cmd"

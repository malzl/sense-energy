#!/usr/bin/env bash
set -eu
umask 077
card=$1
shift
[[ "$card" == 0 || "$card" == 1 ]] || exit 2
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
export CUDA_VISIBLE_DEVICES="$card" GUARD_CARDS=all GUARD_MIN_MIB=0 QUIET_MIN=20
export HF_HUB_OFFLINE=1 SENSE_IFS4=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
if [[ "$1" == lane ]]; then
    shift
    exec "$HOME/fm-envs/chronos3/bin/python" -u code/scripts/hospital_rolling/ifs4_native.py "$@"
fi
printf -v cmd 'exec %q -u %q %s' "$root/.venv/bin/python" "$root/code/scripts/hospital_rolling/ifs4_watch.py" "$card"
printf -v args ' %q' "$@"
exec bash "$HOME/site-agent/scripts/gpu_guarded.sh" "sense_hospital_ifs4_$card" "$cmd$args"

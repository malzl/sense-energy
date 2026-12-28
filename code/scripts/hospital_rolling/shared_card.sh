#!/usr/bin/env bash
# Resume after the booked window, using only a free shared lane. The host
# guard stops this process group on contention and resumes from issue files.
set -eu
umask 077
card=${1:?pass 0 or 1}
[[ "$card" == 0 || "$card" == 1 ]] || exit 2
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
until [ "$(date -u +%s)" -ge 1797936780 ]; do sleep 10; done
export CUDA_VISIBLE_DEVICES="$card" GUARD_CARDS="$card"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
guard="$HOME/site-agent/scripts/gpu_guarded.sh"
if [[ "${2:-}" == lane ]]; then
    # Called only by the guard, once the lane lock has been acquired.
    export SENSE_SHARED_LANE=1
    exec "$HOME/fm-envs/chronos3/bin/python" -u code/scripts/hospital_rolling/dispatch.py
fi
[[ -f "$guard" && -f "/tmp/card$card.lane" ]]
printf -v cmd 'flock /tmp/card%s.lane bash %q %s lane' "$card" "$root/code/scripts/hospital_rolling/shared_card.sh" "$card"
exec bash "$guard" "sense_hospital_6h_$card" "$cmd"

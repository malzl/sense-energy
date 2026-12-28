#!/usr/bin/env bash
# The original benchmark owns its lanes until it finishes. Queue only behind it.
set -eu
umask 077
card=${1:?pass 0 or 1}
[[ "$card" == 0 || "$card" == 1 ]] || exit 2
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
export CUDA_VISIBLE_DEVICES="$card" GUARD_CARDS="$card" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
study=code/scripts/hospital_rolling
cache=results/experiments/clinical_review/profiles/rolling/private/recalibration
if [[ "${2:-}" == lane ]]; then
    export SENSE_EMOS_LANE=1
    for u in 0 24 12 36; do
        for key in temperature solar visit visits chronos2temperature chronos2solar basetemperature basesolar stale rich; do
            printf -v tag "%s_%02d" "$key" "$u"
            donefile="$cache/learned/emos_$tag.npz"
            [[ -f "$donefile" ]] && continue
            "$HOME/fm-envs/chronos3/bin/python" -u "$study/temperature_native.py" "$key" --offset "$u"
            .venv/bin/python -u "$study/temperature_replay.py" "$key" --offset "$u"
            [[ -f "$donefile" ]]
        done
    done
    exit 0
fi
# No lane lock or GPU is taken while waiting.
while tmux has-session -t "=sense_april_shared_$card" 2>/dev/null || [[ ! -s "$cache/main_emos.npz" || ! -s "$cache/visit_emos.npz" ]]; do
    sleep 180
done
guard="$HOME/site-agent/scripts/gpu_guarded.sh"
[[ -f "$guard" && -f "/tmp/card$card.lane" ]]
printf -v cmd 'flock /tmp/card%s.lane bash %q %s lane' "$card" "$root/$study/temperature_lane.sh" "$card"
exec bash "$guard" "sense_hospital_emos_$card" "$cmd"

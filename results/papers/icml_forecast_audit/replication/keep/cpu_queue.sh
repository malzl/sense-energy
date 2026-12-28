#!/usr/bin/env bash
# The Chronos-Bolt Tiny fits that the GPU queue did not reach, on processor cores (bolt_cpu.py), one thread per process.
# Usage: cpu_queue.sh <workers> <further workers at lowest priority>
# First the pretrained model is scored once per dataset. Then the workers take units from one list: two fits of a half-hourly
# dataset, or ten fits of a daily one. Finished fits are skipped, so the script may be stopped and started again.
here=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export FIRST=${1:-8} PY="$here/../../../../.venv/bin/python -Bu $here/keep.py keep/bolt_cpu.py"
unit() { nice -n $([ "${SLOT:-0}" -lt "$FIRST" ] && echo 5 || echo 19) $PY "$@" || echo "FAILED $* ($?)"; }
export -f unit
echo "=== $(date -u +%FT%TZ) pretrained scores"
printf '%s --base\n' uci sense cases favorita admissions | xargs -P 5 -L 1 bash -c 'unit "$@"' _
echo "=== $(date -u +%FT%TZ) fits, $FIRST workers and ${2:-0} at lowest priority"
{
  for r in 0 1 2 3; do for i in 0 1 2 3 4; do for s in uci sense; do echo "$s --rep $r --fold $i"; done; done; done
  for s in cases favorita admissions; do for r in 0 1 2 3; do echo "$s --rep $r"; done; done
} | xargs -P $((FIRST + ${2:-0})) --process-slot-var=SLOT -L 1 bash -c 'unit "$@"' _
echo "=== $(date -u +%FT%TZ) queue finished"

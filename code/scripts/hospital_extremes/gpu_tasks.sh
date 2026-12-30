#!/usr/bin/env bash
# Chronos runs that wait for the lane of a card, one task after the other: bash gpu_tasks.sh CARD "MODEL SCENARIO..." "MODEL SCENARIO..." ...
# Gives way to other users; finished issues are skipped.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CARD=$1; shift
export CUDA_VISIBLE_DEVICES=$CARD PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec 8>/tmp/card$CARD.lane; flock 8
for task in "$@"; do
  echo "$(date -u +%H:%M:%S) START $task"
  bash "$ROOT/../site-agent/scripts/gpu_guarded.sh" sense_tasks$CARD \
    "cd '$ROOT' && nice -n 5 $HOME/fm-envs/chronos3/bin/python -u code/scripts/hospital_extremes/${SCRIPT:-run_rich.py} $task" 8>&-
  echo "$(date -u +%H:%M:%S) DONE $task"
done
echo "TASKS OF CARD $CARD FINISHED"

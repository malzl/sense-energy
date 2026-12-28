#!/usr/bin/env bash
# Chronos runs that wait for the lane of a card, one task after the other: bash gpu_tasks.sh CARD "MODEL SCENARIO..." "MODEL SCENARIO..." ...
# Gives way to other users; finished issues are skipped.
set -u
cd /home/malzn/sense-energy
CARD=$1; shift
export CUDA_VISIBLE_DEVICES=$CARD PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec 8>/tmp/card$CARD.lane; flock 8
for task in "$@"; do
  echo "$(date -u +%H:%M:%S) START $task"
  bash /home/malzn/site-agent/scripts/gpu_guarded.sh sense_tasks$CARD \
    "cd /home/malzn/sense-energy && nice -n 5 /home/malzn/fm-envs/chronos3/bin/python -u code/scripts/hospital_extremes/${SCRIPT:-run_rich.py} $task" 8>&-
  echo "$(date -u +%H:%M:%S) DONE $task"
done
echo "TASKS OF CARD $CARD FINISHED"

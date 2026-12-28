#!/usr/bin/env bash
# One queue per card for the runs of part three. A job gives way to other users (gpu_guarded.sh), stops before
# STOP and resumes from its saved files. Tasks are read from a text file, one command line each, so that new lines
# can be added while the queue runs.
#   CARD=1 STOP="2026-12-28 01:50" bash gpu_night.sh TASKFILE
set -u
cd /home/malzn/sense-energy
export CUDA_VISIBLE_DEVICES=$CARD PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PY=/home/malzn/fm-envs/chronos3/bin/python
END=$(date -u -d "$STOP" +%s)
exec 8>/tmp/card$CARD.lane3; flock 8
i=1
while [ "$(date +%s)" -lt "$END" ]; do
  task=$(sed -n "${i}p" "$1")
  if [ -z "$task" ]; then sleep 10; continue; fi
  [ "$task" = END ] && break
  left=$(( (END - $(date +%s)) / 60 ))
  echo "$(date -u +%H:%M:%S) START $task"
  MINUTES=$left timeout $((left * 60 + 120)) bash /home/malzn/site-agent/scripts/gpu_guarded.sh sense_night$CARD \
    "cd /home/malzn/sense-energy && export MINUTES=$left && nice -n 5 $task" 8>&-
  echo "$(date -u +%H:%M:%S) DONE $task"
  i=$((i + 1))
done
echo "$(date -u +%H:%M:%S) QUEUE ENDS"

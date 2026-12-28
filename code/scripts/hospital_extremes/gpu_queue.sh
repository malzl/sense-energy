#!/usr/bin/env bash
# Chronos scenario runs on card 0 only, one small job at a time. The lane is released at least every
# 12 minutes, so that other queued work can take its turn, and the job gives way to other users.
#   bash gpu_queue.sh "MODEL INPUTS VARIANT..." "MODEL INPUTS VARIANT..." ...
set -u
cd /home/malzn/sense-energy
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
PY=/home/malzn/fm-envs/chronos3/bin/python
for task in "$@"; do
  for k in $(seq 200); do
    left=$(mktemp)
    flock /tmp/card0.lane3 bash /home/malzn/site-agent/scripts/gpu_guarded.sh sense_scenarios \
      "cd /home/malzn/sense-energy && nice -n 10 $PY -u code/scripts/hospital_extremes/run_scenarios.py $task --minutes 12; echo \$? > $left"
    code=$(cat "$left"); rm -f "$left"
    [ "$code" = 75 ] || break
    sleep 5
  done
  echo "TASK $task ended with $code"
  [ "$code" = 0 ] || exit 1
done
echo ALL DONE

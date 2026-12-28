#!/usr/bin/env bash
# Starts studies O and P (practice/PROTOCOL.md): one guarded queue per card (queue.sh) and the matched search on four
# processor cores (practice/library_matched.py). Everything skips what is already saved, so this can be run again after
# a stop. NF names the NeuralForecast environment (python 3.11, neuralforecast 3.4.1, torch 2.9.1+cpu, ray 2.61.0).
K=$(cd "$(dirname "$0")" && pwd); R=$(cd $K/../../../../results/experiments/icml_comparison && pwd)
NF=${NF:-/tmp/claude-1018/s/717772030210/scratchpad/nf}
mkdir -p $R/keep/logs $R/practice/library/matched
echo "=== $(date -u +%FT%TZ) start"
for pair in "1 small" "0 large"; do
  set -- $pair
  CUDA_VISIBLE_DEVICES=$1 setsid nohup flock /tmp/card$1.lane bash ~/site-agent/scripts/gpu_guarded.sh keep-$2 "bash $K/queue.sh $1 $2" >> $R/keep/logs/card$1_$2.log 2>&1 < /dev/null &
done
cd $K/../practice && CUDA_VISIBLE_DEVICES="" setsid nohup taskset -c 20-23 nice -n 15 $NF/bin/python -Bu library_matched.py all --workers 4 >> $R/practice/library/matched/queue.log 2>&1 < /dev/null &
sleep 2; echo "started"

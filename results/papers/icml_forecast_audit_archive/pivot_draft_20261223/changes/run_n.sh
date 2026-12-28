#!/bin/bash
# Study N: four single-thread workers on cores 20 to 23, processor only. A second copy refuses to start.
. /tmp/claude-1018/s/533246995823/scratchpad/nf/grid/env.inc
cd $S/nf/grid || exit 1
exec 9> cpu.lock; flock -n 9 || { echo "already running"; exit 3; }
for part in quick slow; do
  taskset -c 20-23 nice -n 10 $S/nf/env/bin/python -B /home/malzn/sense-energy/code/scripts/icml_comparison/practice/library_queue.py $part --workers 4 > $part.txt 2>&1
  echo "exit $?" >> $part.txt
done

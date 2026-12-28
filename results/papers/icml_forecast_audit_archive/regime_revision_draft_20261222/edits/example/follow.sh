#!/bin/bash
# cross-fit the given searches one after the other, each as soon as its search has finished
S=/tmp/claude-1018/s/533246995823/scratchpad; L=/home/malzn/sense-energy/results/experiments/icml_comparison/practice/library
for s in "$@"; do
  for i in $(seq 360); do [ -f $L/search_$s.json ] && break; sleep 10; done
  [ -f $L/search_$s.json ] || { echo "no search $s"; continue; }
  $S/nf/fit.sh $s > $S/logs/nf_fit_$s.txt 2>&1; echo "seed $s exit $? $(date -u +%H:%M)"
done

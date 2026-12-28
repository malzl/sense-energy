#!/bin/bash
# cross-fits of the configurations chosen by the searches given as arguments, two threads
S=/tmp/claude-1018/s/533246995823/scratchpad
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
exec nice -n 10 $S/nf/env/bin/python -B /home/malzn/sense-energy/code/scripts/icml_comparison/practice/library_example.py fit "$@"

#!/bin/bash
# default searches of AutoNHITS, seeds given as arguments, at most 6 processors
S=/tmp/claude-1018/s/533246995823/scratchpad
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 RAY_USAGE_STATS_ENABLED=0 RAY_FOLDER=$S/r PYTHONDONTWRITEBYTECODE=1 SEARCH_CPUS=6
exec nice -n 10 $S/nf/env/bin/python -B /home/malzn/sense-energy/code/scripts/icml_comparison/practice/library_example.py search "$@"

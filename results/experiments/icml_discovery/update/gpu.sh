#!/bin/bash
set -eu
if [ "$1" != "1" ]; then echo "Only GPU 1 is allocated to this study."; exit 2; fi
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="$1" RUN_CACHE="$2" GPU_STOP="$(date -d '2026-12-17 01:55:00 UTC' +%s)"
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
allowed=$((GPU_STOP-$(date -u +%s)))
if [ "$allowed" -lt 240 ]; then exit 1; fi
timeout --kill-after=15 "$allowed" /home/malzn/fm-envs/chronos3/bin/python -Bu reissue.py "$3" "$4" "$5" "$6" "$7" > "$RUN_CACHE/gpu_$1_$3_$4_$6.log" 2>&1

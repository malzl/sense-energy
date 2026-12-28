#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=3 NUMEXPR_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export END_GPU_UTC=$(date -u -d '2026-12-20 00:29:30 UTC' +%s)
seconds=$((END_GPU_UTC-$(date -u +%s)))
if [ "$seconds" -le 15 ]; then exit 1; fi
umask 077
export PYTHONPATH="$HOME/.cache/uv/archive-v0/-fKtwjxqn24etNfC"
interp=.venv/bin/python
if [[ "$1" == c3* ]]; then interp=/home/malzn/fm-envs/chronos3/bin/python; unset PYTHONPATH; fi
job=$1;shift
exec nice -n 15 timeout -k 6s "${seconds}s" "$interp" -u "code/scripts/covariate_value/$job.py" "$@"

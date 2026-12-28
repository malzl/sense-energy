#!/usr/bin/env bash
# Generate the 112-member weekly forecasts from the annual reports. No outcome scores.
set -euo pipefail
umask 077
if [[ $# -lt 5 || $# -gt 6 ]]; then
    echo "Usage: bash transfer_paths.sh PATHFM_SOURCE MODEL ONTARIO_RAW BRAZIL_RAW WORK [cuda|cpu|check]" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")" && pwd)
source_path=$1
model=$2
ontario=$3
brazil=$4
work=$5
device=${6:-cuda}
case "$device" in
    cpu|cuda|check) ;;
    *) echo "Use cuda, cpu or check" >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$source_path/src"
python -B "$root/../transfer/ontario.py" "$ontario" "$model" "$work" --contexts-only
python -B "$root/../transfer/brazil.py" "$brazil" "$model" "$work" --contexts-only
if [[ "$device" != check ]]; then
    python -B "$root/sample_paths.py" "$model" "$work" "$work" --device "$device" --tasks ontario brazil
fi
python -B "$root/verify_transfer.py" "$work"

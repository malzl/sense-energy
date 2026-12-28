# Reproducing the released forecast comparisons

The code is in [followup/released](../../../../../code/scripts/icml_comparison/followup/released). Run commands from the repository root in the project environment. The full TimesFM comparison on fev-bench and most GIFT-Eval comparisons used GPU 0. Keep CPU work at low priority. Scripts that produce case scores reuse existing files. For an independent rerun use a fresh working directory with the same project structure and source data.

## Data and software

* The [fev submission archive](https://github.com/autogluon/fev/tree/6bd73527501b18701b3410dde9064b0e10e96375/benchmarks/fev_bench/results) supplies the task definitions and training flags. The [replication note](../../../../papers/icml_forecast_audit/replication/README_released.md) describes the archive and source labels. The tar file resides at `results/experiments/icml_comparison/observed/fev-6bd7352.tar.gz`. The time series come from [autogluon/fev_datasets](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc). The three submissions checked here use 100 tasks. Tasks can share data.
* The [GIFT-Eval scores](../gift/README.md) identify 97 tasks. The [forecast samples](../gift_windows/SAMPLING.md) supply the selected historical observations and targets from [Salesforce/GiftEval](https://huggingface.co/datasets/Salesforce/GiftEval/tree/30841734ac5cfddbd0c3bad6d09d2b6b32becbb0). No training indicator for TimesFM 2.5 or TimesFM 3 was inferred from the Moirai comparisons.
* The versioned checkpoints for [TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch/tree/1d952420fba87f3c6dee4f240de0f1a0fbc790e3), [TimesFM 3](https://huggingface.co/google/timesfm-3.0-pytorch/tree/297aa8f81ab7e152fa70c00de64e2da596d50572) and [Moirai 2.0](https://huggingface.co/Salesforce/moirai-2.0-R-small/tree/30f43ff08c8494f4943ae1521e9d4e94a0fbb389) and the fev time series reside under the default Hugging Face hub cache. The scripts use the snapshot identifiers in those links and load weights locally.
* The runs used Python 3.13, PyTorch 2.5.1+cu121, timesfm 3.0.1, NumPy 2.5.3, pandas 2.3.3 and PyArrow 25.0.1. Moirai used uni2ts 2.0.0 in a separate import directory. For this environment, that directory contains uni2ts, lightning, pytorch-lightning, lightning-utilities, torchmetrics, jaxtyping, wadler-lindig and hydra-core. Set `MOIRAI_DEPS` to an equivalent installation.
* The temporal comparisons need the cached NESO wind observations and the authorised SENSE panel. The historical comparison of models with known access uses the scores of the [earlier controlled experiment](../../../../../code/scripts/icml_comparison/EXPOSURE_AND_FREQUENCY.md) in `results/experiments/icml_comparison/overlap`. Keep the clinical data in the authorised workspace.

## Commands

The commands below assume the raw files and weights are in place and the GIFT-Eval sampling script has run. The GPU commands stop if the device is occupied. No GPU is required to recompute summary tables from the saved scores.

```bash
set -eu
S=code/scripts/icml_comparison/followup/released
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES='' CUDA_DEVICE_ORDER=PCI_BUS_ID
nice -n 15 .venv/bin/python -B "$S/windows.py"
for n in 64 256; do
  for v in 25 3; do
    test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 50
    nice -n 15 env CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B "$S/inference.py" --device cuda --version "$v" --count "$n"
  done
done
test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 50
nice -n 15 env CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$MOIRAI_DEPS" .venv/bin/python -B "$S/second.py" --device cuda
for n in 14 2; do
  test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 50
  nice -n 15 env CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B "$S/paired.py" --device cuda --interval "$n"
done
test "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 50
nice -n 15 env CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B "$S/gift.py" --device cuda
```

The first run with up to 64 cases per task used both CPU and GPU workers. The smaller TimesFM comparison in the [note](README.md) takes those same cases from the larger run on GPU 0. The smaller run can differ numerically, as can forecasts from a different batch size. For GIFT-Eval the command above uses one GPU throughout. The original run finished the final four TimesFM 3 tasks and the additional continuous head calculation on CPU, as described in the [note](README.md). Files ending in .partialcpu are duplicate computations excluded from the analysis.

```bash
S=code/scripts/icml_comparison/followup/released
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for n in 64 256; do
  nice -n 15 .venv/bin/python -B "$S/analysis.py" --count "$n"
done
for script in replication_dates robust known incremental figure; do
  nice -n 15 .venv/bin/python -B "$S/$script.py"
done
nice -n 15 .venv/bin/python -B "$S/robust.py" --moirai
nice -n 15 .venv/bin/python -B "$S/gift.py" --summarize
nice -n 15 .venv/bin/python -B -m pytest -q -p no:cacheprovider "$S/test_followup.py"
```

The checks reconstruct a discrete CRPS by direct enumeration, verify task counts and matching keys, recompute the primary estimates and examine the ordering of forecast dates. The table for the release comparison reports changes in the percentage reduction in CRPS. The fev source comparisons instead use ratios of geometric means. These two contrasts have different units.

# Rebuilding the controlled exposure pilots

Run commands from the repository root. The pilots use development observations only. The runner starts each original script in its own CPU process and redirects panel loading before the script imports it. It calls `experiments.panel(source, final=False, raw=True)`. The original Parquet file is sufficient for SENSE. No previous panel, roster or forecast files are needed.

## Python environment

The pilot environment used CPython 3.13.13 on Linux, PyTorch 2.5.1+cu121 on CPU and the versions below. The commands install CPU PyTorch in an isolated environment. The original PyTorch build can also run the pilots on CPU. Small numerical differences are possible across builds, CPUs and thread settings.

```bash
python3.13 -m venv .venv-pilots
source .venv-pilots/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python -m pip install numpy==2.5.3 pandas==2.3.3 pyarrow==25.0.1 \
    scipy==1.18.1 scikit-learn==1.9.0 transformers==5.16.1 \
    chronos-forecasting==2.3.1 accelerate==1.14.0 einops==0.8.2 \
    huggingface-hub==1.30.0 safetensors==0.8.0 tokenizers==0.23.2
export PILOT_INPUTS="${HOME}/.cache/sense-icml27"
python -m pip install --only-binary=:all: --no-deps \
    --target "$PILOT_INPUTS/packages" granite-tsfm==0.3.12
export PYTHONPATH="$PILOT_INPUTS/packages${PYTHONPATH:+:$PYTHONPATH}"
export FEV_DATA="$PILOT_INPUTS/fev/d3e7e720f4158eab03ebcb021f1cce779cd92acc"
P=code/scripts/icml_2027
```

The `granite-tsfm` wheel supplies `tsfm_public` for TinyTimeMixer. The dependencies above cover the model import used here. If it is installed already, the runner inherits the normal Python import path. No code from a downloaded checkpoint is required.

## Public inputs

[pilot_inputs.py](pilot_inputs.py) pins each artifact by SHA-256. Use the first command on a connected machine to fetch missing public files. It checks existing files, rejects a mismatched digest and leaves that file unchanged. The second command only checks local files. Both commands accept `--only bolt ttm uci` to omit the regional reference inputs. All seven files together occupy about 323 MB. For offline use, transfer only the verified public files and install the dependencies locally.

```bash
python "$P/pilot_inputs.py" --download
python "$P/pilot_inputs.py"
```

The table gives paths relative to `PILOT_INPUTS`, which defaults to `~/.cache/sense-icml27`. Each environment variable overrides its individual path. The download helper and replay runner use the same path rules.

| Override | Default relative path | Pinned public source |
| --- | --- | --- |
| `BOLT_TINY` | `bolt/` | [Chronos Bolt Tiny](https://huggingface.co/amazon/chronos-bolt-tiny/tree/b2a474ce261ca45f27a2113e01fc731cf34f9095), config.json and model.safetensors |
| `TTM_ROOT` | `ttm/` | [IBM Granite TTM R2](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2/tree/d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f), config.json and model.safetensors, 512 input slots and 96 output slots |
| `UCI_ZIP` | `uci.zip` | [ElectricityLoadDiagrams20112014](https://doi.org/10.24432/C58C86), original ZIP including LD2011_2014.txt |
| `FEV_DATA` | `fev/d3e7e720f4158eab03ebcb021f1cce779cd92acc/` | [AutoGluon fev_datasets](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc), one train-00000-of-00001.parquet under each of entsoe/30T and ercot/1H |

The regional files support a separate regional reference. The exposure pilots use SENSE and UCI. Keep `FEV_DATA` exported when using the regional reader directly. The public downloader has no private source or upload step.

## Private local input

On an authorized machine, put the original SENSE file at `code/data/external/energy_systems_catapult.nhs_energy_consumption.nhs_trust_consumption_data.parquet`, or point `SENSE_RAW` to the file outside the repository. [raw_sense.py](raw_sense.py) checks SHA-256 `b5938864704418743b102dc0393745dda724c73af7cb919d99b4da20b5de4418` and verifies the reconstructed historical panel in memory. Keep the delivery and all private identifiers in the authorized environment.

The development reader selects 55 sites across 14 trusts through 30 May 2025, excluding the four transfer trusts. UCI uses the first 64 customers in the fixed hash order through 30 December 2013. The joint history and target availability screen in [exposure.py](exposure.py) further restricts the matched trials.

## Replay

```bash
python "$P/rebuild_pilots.py" --plan
python "$P/rebuild_pilots.py" --jobs 2
```

The plan prints all job names without opening data or weights. The replay checks local public inputs and disables Hugging Face network access in workers. Two jobs run concurrently by default. Choose `--jobs 1` for serial execution or up to `--jobs 8` on a machine with sufficient RAM and CPU cores. Use `--out DIRECTORY` to override the default `results/experiments/icml_2027/rebuilt/`. Reruns replace aggregate CSVs with the same names in that directory.

| Script | Seeds | Schedule |
| --- | --- | --- |
| [exposure.py](exposure.py) | 103 | Seven window shifts, 63 supervised labels, checkpoints at 1, 4 and 16 epochs |
| [dose.py](dose.py) | 103 and 226 | Equal update budget across 0, 1, 4 and 16 exact exposures, with group splits |
| [crops.py](crops.py) | 103 | Fixed early origin, one random origin per case, and all 16 origins |
| [origins.py](origins.py) | 103 | Matched 48 labels, evaluation at offsets 0, 1, 7 and 15 |
| [withheld.py](withheld.py) | 103 | Same training, additional forecast at midnight without the 15 new observations |
| [alternate.py](alternate.py) | 103 | TinyTimeMixer with 48 matched labels, evaluation at offsets 0 and 15 |

Each Bolt job uses three PyTorch threads and a learning rate of 0.0001. The single TinyTimeMixer job runs SENSE and UCI in sequence with four threads and the same learning rate. The runner preserves the original schedule and seeds in every job. To replay only the public Bolt trials without the SENSE file or TinyTimeMixer wheel, use

```bash
python "$P/rebuild_pilots.py" --only exposure-uci-103 dose-uci-103 dose-uci-226 crops-uci-103 origins-uci-103
```

## Additional Chronos-3 experiment

The second probabilistic model uses a separate environment and a CUDA device.
The reference run uses physical GPU 0 on an NVIDIA A100 with 40 GB of memory.
Only this experiment requires the second interpreter. Install the matching
CUDA build of PyTorch for the machine. Populate the local Hugging Face cache
before the offline run. No clinical observations are needed for this step.

~~~sh
python3.12 -m venv .venv-c3
export CHRONOS3_PYTHON="$PWD/.venv-c3/bin/python"
"$CHRONOS3_PYTHON" -m pip install torch==2.15.0 triton==3.9.0 chronos-forecasting==3.0.0 transformers==5.26.0 accelerate==1.16.0 numpy==2.5.5 pandas==3.1.2 pyarrow==26.0.1
"$CHRONOS3_PYTHON" -c 'from huggingface_hub import snapshot_download; snapshot_download("amazon/chronos-3-base",revision="82143e8cca0640097599f53020829e66423e1f20",allow_patterns=["config.json","model.safetensors"])'
~~~

The script uses the default cache at ~/.cache/huggingface/hub. It trains
the model with the native quantile loss through the model forward method.
This is a custom experiment. The release does not provide pipeline
fine-tuning. The script tests CUDA graph and ordinary updates on synthetic
inputs, restores all parameters and optimiser state before each fit, then
retains only aggregate score tables. The scores use 103 quantiles with
weights given by adjacent quantile midpoints. The daily total is divided
by 48 for comparability with the single step score.

## Additional controls

The standard build uses crop_contrasts.py for paired schedule comparisons.
It uses sparse.py for complete fits at different rates of repeated exposure
and aligned.py for the controls matched on clock time and weekday. Each of
the latter two scripts accepts --jobs to set the CPU process count. Set
SENSITIVITY_JOBS when running make paper. For an offline build, point
CHRONOS3_PYTHON to the second interpreter before starting Make.

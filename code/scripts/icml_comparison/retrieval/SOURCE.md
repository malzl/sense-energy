## Wind forecast reconstruction

The analysis in the parent folder runs on a CPU using the included aggregate data. The optional reconstruction here requires the original public series, model weights, Python, NumPy, pandas, PyArrow, PyTorch and TimesFM. The scripts use local copies and do not download data. The model revisions are `google/timesfm-2.5-200m-pytorch` at `1d952420fba87f3c6dee4f240de0f1a0fbc790e3` and `google/timesfm-3.0-pytorch` at `297aa8f81ab7e152fa70c00de64e2da596d50572`. Place these under the usual Hugging Face cache. The default data location is the cached `autogluon/fev_datasets` snapshot at `d3e7e720f4158eab03ebcb021f1cce779cd92acc`. To override it, set `WIND_DATA` to the snapshot directory that contains `kdd_cup_2022`.

Run from the extracted source directory. The first Python command uses one GPU and writes about 310 MB of model outputs to the selected working directory. The two scoring commands run on a CPU and can reuse the same files.

```bash
export WIND_BASE="$PWD/work"
CUDA_VISIBLE_DEVICES=0 python forecasts.py timesfm-2.5 timesfm-3
python dates.py
python opposite.py
```

The forecast script contains the public wind loading, context construction and inference functions from the experiment. Dates and opposite generate the farm and split-turbine summaries under `work/retrieval`. In the source files, `raw`, `r3` and `t10` designate Direct, Repeated and Original. The last number in each forecast label gives the hours replaced. The electricity comparison is included as aggregate data only. It is separate from the public wind inference code.

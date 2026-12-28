# PathFM comparison and public data coverage

These are local experiments. All paths and SENSE results stay in the private
project directory. The empirical scorer comes from the original release. The
31-task pilot uses a sample of the public cases, so its aggregate scores cannot
be compared with the published 94-task leaderboard.

## What ran

We ran [PathFM-300M](https://huggingface.co/autogluon/pathfm-300m/tree/7a365c501033584acae524dc5fb7331306cf7156)
from [the original repository](https://github.com/autogluon/PathFM/tree/8a3a42c05ce84981bc0fa292d5503b3f2ea22a8b).
The script checks the source revision, tracked source changes, configuration
and model SHA-256. It uses 32 stratified paths, one parallel step, a token
budget of 32,768, seed 42, batches of 64, at most 8,192 past observations,
and no cross learning. The model received histories alone. Inference used the
local Chronos environment with Torch 2.15.0 and Chronos 3.0.0. The released
package specifies Torch 2.9.1 and Chronos 2.3.1. The repository environment
for this pilot has fev 0.10.0, versus 0.9.0 in the release.

Every file under `results/experiments/icml_path_pilots/pathfm/` named
`{source}.npy` contains raw float32 samples ordered as case, member, horizon.
The files `manifest.json` and `manifest_full.json` record versions, settings,
case and context hashes, file hashes, streams and runtime.

- The public pilot follows the archived IDs and windows from `panel.inputs`.
  The sample includes 7,075 of the 38,130 available item-windows across
  31 tasks. Each public stream follows the original 100-task order.
- `sense.npy` covers 2,048 evenly spaced cases among the 18,535 eligible
  site-days. `sense_full.npy` follows `inputs("sense", full=True)`. The
  model forecasts 63 slots from the final observed slot at 16:30. Removing
  the 15 intervening slots gives 48 forecasts for the target day. Each
  eligible case has 64 earlier days with complete outcomes available at the
  forecast origin. The full run reproduced all 2,048 initial cases exactly.

## Scoring and reproduction

Run commands from the repository root with the indicated local checkouts.
The two inference calls require an available GPU 0. The checks and inventory
are CPU tasks. Supply the official source at the revision above and the
downloaded checkpoint directory if those temporary paths have expired.

```bash
P=code/scripts/icml_path_pilots
R=/tmp/paths-XcKXbusG/PathFM
W=/tmp/sense-pathfm300-20261218
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
CUDA_VISIBLE_DEVICES=0 "$HOME/fm-envs/chronos3/bin/python" -B "$P/pathfm_matched.py" --repo "$R" --weights "$W"
CUDA_VISIBLE_DEVICES=0 "$HOME/fm-envs/chronos3/bin/python" -B "$P/pathfm_matched.py" --repo "$R" --weights "$W" --full-sense
.venv/bin/python -B "$P/pathfm_check.py" --repo "$R"
.venv/bin/python -B "$P/pathfm_check.py" --repo "$R" --benchmark-storage
.venv/bin/python -B "$P/pathfm_check.py" --repo "$R" --full-sense
.venv/bin/python -B "$P/pathfm_public.py" --repo "$R" --group controls
.venv/bin/python -B "$P/pathfm_public.py" --repo "$R" --group projection
.venv/bin/python -B "$P/pathfm_public.py" --repo "$R" --group alternatives
.venv/bin/python -B "$P/pathfm_stream.py" --repo "$R" --metadata /tmp/paths-XcKXbusG/public_fev_metadata.json
```

The public scorer invokes the released `benchmarks.path_scores.score_task`
with native samples and the empirical score protocol. The output columns
give the energy score, variogram score with power 0.5, energy score of
differences and CRPS for the sum, maximum and first passage. The first
passage threshold comes from recent observed values. All six losses are
finite with zero exclusions on the matched sample. `public_official.csv`
uses original float32 sample values. `public_storage.csv` repeats the test
with the release storage cast to float16 whenever a window fits, otherwise
float32. The relative change in the geometric mean across tasks and losses
is below 0.001%. Individual first passage scores change by up to 1.30%.
Use the same precision across methods.

The control, projection and alternative groups write `public_{group}.csv`.
The optional `--models` argument selects model subdirectories, each of which
may contain its own set of keys. Each key must appear in all 31 public files.
The `fps6` column gives the geometric mean of six raw losses within a task.
Compare methods by ratios on identical tasks. The scale of this column
differs from published FPS skill.

## Coverage of the 94 public tasks

The [pinned fev dataset](https://huggingface.co/datasets/autogluon/fev_datasets/tree/f71c0fff4cf81283a2c43e7f3a73aa4f9826aef8)
has a different revision from the local cache. All local parquet files match
the SHA-256 values in the [pinned file metadata](https://huggingface.co/api/datasets/autogluon/fev_datasets/revision/f71c0fff4cf81283a2c43e7f3a73aa4f9826aef8?blobs=true).
The inventory can read this JSON with `--metadata` or run without repeating
hash checks. No raw public data download is required here.

We exercised all 94 tasks on CPU through the original fev window splitter.
The resulting inventory is `public_inventory.csv`. The table gives counts
after fev applies its context and horizon requirements. One item-window can
have several target channels.

| Group | Tasks | Unique files | Raw rows per distinct file, summed | Item-windows | Target channels across windows |
|---|---:|---:|---:|---:|---:|
| Current task list, before subsampling | 31 | 31 | 4,988 | 38,130 | 38,130 |
| Additional tasks | 63 | 60 | 122,550 | 171,876 | 193,210 |
| Full path benchmark | 94 | 91 | 127,538 | 210,006 | 231,340 |

The 94 tasks are the subset of 100 fev tasks for which all six reference
scores are defined. The reference first passage score is missing for
`rohlik_orders_1D`, `hierarchical_sales_1D`, `kdd_cup_2022_10T`,
`uci_air_quality_1H`, `uci_air_quality_1D` and `fred_md_2025/macro`.
The original FPS script checks coverage of all 100 tasks before it computes
skill on the 94 common tasks. Use `tasks(repo, all_tasks=True)` or
`--all-tasks` for full coverage. We also verified inputs for the six other
tasks, which add 2,606 item-windows and 3,699 target channels. See
`public_excluded_inventory.csv` for their counts.
The raw files required for 94 tasks occupy 570 MB. The largest task
requires 119 MB for all its float32 paths. Storing all 94 tasks takes
1.092 GB per method. Score and release one task at a time to limit disk use.
Keep only scores and the settings needed to reproduce paths.

The additional tasks cover 31 single targets with dynamic covariates,
25 tasks with multiple targets and no dynamic covariates, and 7 with both.
Four current tasks also specify static features. For full-input comparisons
use the native task interface with the same known future, past-only and
static fields available to each method. Where support differs, run a
separate comparison with target history alone for every model. Forecast each
target separately and restore the original target and window order before
scoring. Mark the restricted inputs explicitly. The released six scores
assess each target over time separately and cannot validate dependence
between target channels.

`pathfm_stream.tasks(repo)` gives each name, original stream index and task
configuration. `pathfm_stream.windows(repo, cfg)` yields one batch at a time.
The Arrow reader sorts item IDs in memory and avoids materialising a second
dataset on disk. The native fev splitter supplies `past` and `future` inputs.
Only `past` includes target histories. The `ctx` array has shape
`[batch, target, time]` with left NaN padding and at most 8,192 steps.
The observed `y` array is `[batch, horizon, target]` and must remain apart
from the inputs. The official helpers compute `se` and `tau` from the full
history before truncation. All 38,130 previous windows agree on targets,
seasonal scales, thresholds and window assignments.

The full benchmark needs the native handling of incomplete observations.
Among the additional target channels, 3,255 have incomplete outcomes,
1,241 lack thresholds and 2,055 have invalid scales. These counts overlap.
All 230 channels with empty histories occur in `gvar` and lack usable
seasonal scales. For a history-only model that requires finite inputs,
use a common fixed finite placeholder forecast for such channels and
record exclusions by score. Preserve other partial histories and let
the released scorer apply its masks. The 31-task scorer here asserts
complete cases and must remain separate from that full evaluation.
`pathfm_stream.score_stream(repo, cfg, forecast)` accepts a callback with
inputs only. Return an array with dimensions batch, 32 members, forecast
horizon and target. The function uses the original dump writer, storage
precision and exclusion rules. It deletes temporary files after each task.
We checked this interface with a constant last observation on
`proenfo_gfc14`, `ETT_1W`, `gvar` and `uci_air_quality_1D`. The latter
returns the expected undefined first passage score. The full inventory
verified inputs. Complete benchmark model predictions remain outstanding.

## Additional subhourly tasks

We also tested the seven other tasks with an explicit subhourly interval in
the name. We used the same target history for each model and omitted all
covariates. We forecast each target channel separately, retaining the
original item, target dimension and window indices for aggregation. The
scale and threshold come from the original history before truncation to
8,192 steps. A case must have a finite final observation, complete future
observations, a positive finite seasonal scale and a finite threshold.
We used every eligible case.

| Task | Target channels per series | Horizon in steps | Retained cases |
|---|---:|---:|---:|
| entsoe_15T | 1 | 96 | 120 |
| entsoe_30T | 1 | 96 | 120 |
| solar_with_weather_15T | 1 | 96 | 20 |
| kdd_cup_2022_30T | 1 | 96 | 1,339 |
| ETT_15T | 7 | 96 | 280 |
| jena_weather_10T | 21 | 144 | 420 |
| bizitobs_l2c_5T | 7 | 288 | 140 |

One KDD case had an incomplete outcome. The remaining 2,439 cases include
repeated windows of the same series. The two ENTSO-E tasks also come from
the same data source. This extension tests the original observation on
additional tasks and does not provide seven independent data sources.
The first four subhourly tasks motivated this choice, so keep their
results separate. Peak ramp CRPS is an additional metric outside the
six FPS scores.

Use the same environment variables as above. The input archives are under
`extra/` with `extension_manifest.json`. PathFM uses the same sampling
parameters as the pilot, with output hashes in `pathfm/manifest_extension.json`.

```bash
.venv/bin/python -B "$P/extension.py" prepare --repo "$R"
CUDA_VISIBLE_DEVICES=0 "$HOME/fm-envs/chronos3/bin/python" -B "$P/extension.py" forecast --repo "$R" --weights "$W"
```

# Replaying the ICML feasibility checks

See the [current recommendation](../../../results/reports/icml_decision.md) and [initial research brief](../../../results/reports/icml_routes.md). All commands below run from the project root on CPU. The scripts produce aggregate results and use local inputs only. They need no service credentials. The local run logs are in `results/experiments/icml_routes/` and are ignored by Git.

## Inputs

* [AutoGluon FEV snapshot](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc) under the Hugging Face hub cache. The sensor experiments use `LOOP_SEATTLE/5T`, `M_DENSE/1H`, `entsoe/1H` and `proenfo_gfc12`. The peak experiment needs `ercot/1H` and `LOOP_SEATTLE/1H`. The update experiment needs `m5/1D`, `hospital_admissions/1D` and `LOOP_SEATTLE/1H`. These are custom windows. The results have no official benchmark interpretation.
* [Bolt Tiny input checksums](../icml_2027/pilot_inputs.py) and [Chronos-3 Tiny snapshot](https://huggingface.co/amazon/chronos-3-tiny/tree/54f1ce6f9b179e4d276c025ba91ccb17c93df235) for the update experiment. Use the actual directory containing each config and safetensors file. For a different installation set `BOLT_TINY`, `C3_TINY` and `FEV_DATA`. The other public scripts accept the FEV path with `--root` or `--snapshot`.
* [deadlines.py](deadlines.py) uses the restricted local [SENSE CPU residual store](../hospital_rolling/CPU_RESIDUALS.md). It checks the metadata, forecast offsets and masks and prints no site records. The public hospital admissions counts in the other experiment are a different dataset.

The local environment used Python 3.13, NumPy 2.5.3, PyArrow 25.0.1, SciPy 1.18.1, Torch 2.5.1 and Transformers 5.16.1. The default Chronos package was 2.3.1. The Chronos-3 commands put the local 3.0.0 distribution first on the Python path. Temporary paths below refer to this host.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
P=code/scripts/icml_routes
export BOLT_TINY=/tmp/sense-icml27-bolt
.venv/bin/python -B "$P/updates.py"   # synthetic checks, no weights
.venv/bin/python -B "$P/optimum.py"   # small numerical optima, no weights
for cap in 8 16
do
  .venv/bin/python -B "$P/updates.py" --model bolt --cap "$cap"
  PYTHONPATH=/tmp/sense-chronos3-3.0.0 .venv/bin/python -B "$P/updates.py" --model c3 --cap "$cap"
done
export OMP_NUM_THREADS=1
for seed in 20261225 41
do
  .venv/bin/python -B "$P/sensors.py" --seed "$seed"
  .venv/bin/python -B "$P/recipients.py" --seed "$seed"
done
.venv/bin/python -B "$P/missing_peaks.py"
.venv/bin/python -B "$P/deadlines.py"  # restricted local inputs only
```

## Checks and interpretation

* [sensors.py](sensors.py) reserves one random group for evaluation without refresh. It reports both panel and group scores and verifies the residual calculation against a direct ridge solve. It standardises each variable on earlier records. Acquisition of a sensor reveals the last two completed bins, and the next bin is predicted. The last all-sensor value is at index t−3. A two-bin embargo protects each fitting boundary. The five candidate penalties are chosen on validation by summing the stale and all-fresh MSEs. One penalty per panel is held fixed across policies.
* [recipients.py](recipients.py) repeats the exercise for disjoint groups so that every sensor is evaluated once as a delayed target. Each group has a **separate** budgeted counterfactual. Training uses the full earlier panel. All columns use the same ridge decoder given a set of packet indices. A switch of selection can retain the t−2 measurement purchased on the preceding step. The clock uses four equal parts of the source day measured from the first record. The state adds a split at the training median absolute movement across the stale network, after centring each lag and standardising each series. Both use a 75% within-group residual covariance estimate and 25% of the global ridge objective. The interval draws resample consecutive blocks of seven days together across sensors, including the last partial block. Both scripts condition on fits and recipient groups.
* [updates.py](updates.py) checks seven random systems on every one of 216 possible outcome triples, checks a coherent system and verifies the score bound for every evaluated sequence. It uses each series' final 149 observations, drawing at most 64 complete series per panel by a fixed permutation. Prior history, the next reading supplied on each branch and all scored outcomes use the same alphabet. Quantiles are rounded to the closest integer, clipped to support and weighted by the intervals between successive probability midpoints. The model runs independently on each context. The partial-query policies see only their queried branches before issue. The full table is calculated for comparison, so the script measures no inference saving.
* [missing_peaks.py](missing_peaks.py) validates 40 six-hour problems by enumeration and verifies the true gap lies inside the joint bounds on each masked day. Its daily points use equal window weights, then equal dates within series, then equal series. Each withheld reading can take any nonnegative value.
* [deadlines.py](deadlines.py) learns each arm's timing benefit on completed days, then fixes the linear coefficients. It chooses the earlier deadline for exactly half of eligible sites rounded down. Separate rankings stress each model pair and minimise each model's own mean error. The choice is made before checking target completeness. The random comparator is its exact conditional expectation. Intervals use 3,999 shared exponential draws on 14-day calendar blocks.

## Weather and sampled forecasts

[Research decision](../../../results/reports/icml_weather_routes.md) · [Identification note](../../../results/reports/icml_ensemble_identification.md)

All of these are CPU replays. The weather scripts use [GHCNh](https://registry.opendata.aws/noaa-ghcnh/) and ECMWF open data under `code/data/external`. They require the local IFS site extracts and restricted geographic lookup under `code/data/geo`, even though the targets are public station temperatures. Keep that mapping local. The PathFM experiment uses the [existing public case selection](../../../results/papers/icml_literature_review/pfn_general/calibration/public_inputs.py) and saved `paths_*.npz` under `CALPUBLIC`, which defaults to `/tmp/sense_cal_public_1218`. No weather data or AWS credentials are needed to replay PathFM.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=code/scripts/icml_routes
.venv/bin/python -B "$P/weather_updates.py"
.venv/bin/python -B "$P/weather_budget.py"
.venv/bin/python -B "$P/weather_size.py"
.venv/bin/python -B "$P/weather_contrast.py"
.venv/bin/python -B "$P/weather_smoothing.py"
.venv/bin/python -B "$P/weather_smoothing.py" --repeat
.venv/bin/python -B "$P/path_contrast.py"
```

* [weather_updates.py](weather_updates.py) joins the nearest reporting station per eligible cell, requiring at least 100 valid reports at 00 or 12 UTC in 2024. It averages duplicate exact timestamps. It excludes impossible values and filters source-specific quality codes. It fits Gaussian residuals and mean changes within lead and verification hour, splitting at earlier IFS spread quintiles. Single-issue comparisons use the initial ensemble on this same matched sample. Weekly intervals use 3,999 exponential reweightings of shared calendar blocks with fixed fits.
* [weather_budget.py](weather_budget.py) uses a separate question for each threshold above 5, 10, 15 and 20 °C. Fit the joint counts and outcome frequencies pooling the four questions within lead and hour. Integrate over the two independent random member orders, including dependence of the final allocation on the first five votes. The split-vote rule waits on any disagreement and spends all remaining votes at the chosen time. The hindsight fixed baseline includes allocations with no early votes. The intervals condition on its selected split.
* [weather_size.py](weather_size.py) uses all ordered pairs of distinct members. An ordered pair contributes its midpoint plus a multiplier times half its signed difference. Choose the multiplier from 0 to 3.6 by 0.1 within lead and hour using four randomly retained members shared across locations and leads per issue. The script validates the overlap formula on all 70 subsets of four out of eight. At deployment score all 2,450 ordered pairs exactly. The Gaussian comparator fits a shift, variance intercept and nonnegative variance slope by CRPS.
* [weather_contrast.py](weather_contrast.py) analytically integrates between sorted temperatures, checks identification at archive sizes 1 through 6 and constructs two populations with equal three-draw laws and opposing optimal actions. [weather_smoothing.py](weather_smoothing.py) verifies the moment calculation by enumeration, evaluates the preselected temperature thresholds for the smoothing sensitivity and optionally repeats the selected AIFS width with 200 new masks. The log for this last step is `weather_repeat.txt`. Group labels ending in .0 and .5 indicate 00 and 12 UTC respectively.
* [path_contrast.py](path_contrast.py) checks case indices and draws one random four-path subset per case shared over time. It compares exact and expected direct contrasts to 200 random archives. [member_risk.py](member_risk.py) solves the minimax calculation for a single threshold with zero coefficients at the endpoints. Its dual check uses the SLSQP multipliers in the installed SciPy version. Error in a gap, mean cost of the selected forecast and reversal counts measure different things.

## Do forecasts know which cases will be hard?

The [cross-domain comparison](../../../results/reports/icml_forecast_uncertainty.md) uses earlier and later dates from the same saved models. LightGBM 4.7.0 is needed for the matched comparisons. There are four sets of input files.

* The 31 public case sets in `results/experiments/icml_scout/public/data`, their cached PathFM and Chronos-3 predictions in `CALPUBLIC`, the raw FEV Arrow cache at the revision above, the archived task parameters from the local FEV tarball named in [fev_split.py](fev_split.py) and the [benchmark table](../../../results/papers/icml_forecast_audit/replication/tables/released_benchmark.csv).
* [Public weekly data](../../../results/experiments/icml_discovery/revision/native/README.md) in `PF_WEEK` with the original fingerprints and checked targets.
* [Restricted weekly inputs](../../../results/experiments/icml_discovery/clinical_weekly/README.md) in `PF_WEEK` and `SENSE_WEEK`. These paths are temporary on this host. Keep site files local.
* The same ECMWF and NOAA inputs as above. [weather_paths.py](weather_paths.py) verifies the station matches at 00 and 12 UTC before using intermediate six-hourly outcomes. It requires observations at all seven leads.

Run all the commands below for the combined summary. The public FEV checks alone only require the first group of inputs. Use only the corresponding commands and read the individual logs for a partial replay.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CALPUBLIC=/tmp/sense_cal_public_1218 PF_WEEK=/tmp/native-pf.c5Sgv9VU
export SENSE_WEEK=/tmp/sense_update.q5cgWmHc
P=code/scripts/icml_routes
D=results/experiments/icml_routes
mkdir -p "$D"
.venv/bin/python -B "$P/fev_split.py"
.venv/bin/python -B "$P/weather_paths.py" > "$D/weather_paths.txt"
.venv/bin/python -B "$P/duration_check.py" > "$D/duration_check.txt"
.venv/bin/python -B "$P/duration_check.py" --weather > "$D/duration_weather.txt"
for domain in fev power sense weather
do
  args=()
  if [ "$domain" != power ]; then args=("--$domain"); fi
  if [ "$domain" != sense ]; then
    .venv/bin/python -B "$P/spread_parts.py" "${args[@]}" > "$D/spread_$domain.txt"
  fi
  .venv/bin/python -B "$P/spread_validation.py" "${args[@]}" > "$D/validate_$domain.txt"
  .venv/bin/python -B "$P/spread_direction.py" "${args[@]}" > "$D/direction_$domain.txt"
  .venv/bin/python -B "$P/spread_matched.py" "${args[@]}" > "$D/matched_$domain.txt"
  .venv/bin/python -B "$P/spread_matched.py" --sides "${args[@]}" > "$D/sides_$domain.txt"
  .venv/bin/python -B "$P/spread_step.py" "${args[@]}" > "$D/step_$domain.txt"
done
.venv/bin/python -B "$P/spread_summary.py" > "$D/uncertainty_summary.txt"
cat "$D/uncertainty_summary.txt"
```

[duration_check.py](duration_check.py) is a separate aggregation diagnostic on the original samples. [spread_parts.py](spread_parts.py) includes SENSE in its default weekly run. [spread_validation.py](spread_validation.py), [spread_direction.py](spread_direction.py) and [spread_matched.py](spread_matched.py) use identical dates and loaders with separate SENSE and power commands. The first fits one blend, the second tests separate weights by direction or tail, and the third fits the same quantile trees with different forecast information. [spread_summary.py](spread_summary.py) checks matching row counts and identities for 74 model and task pairs, including common score contrasts. Aggregate logs contain no site identifiers.

[spread_step.py](spread_step.py) independently refits the quantile updates. It checks the exact best step against enumeration on 50 discrete examples and verifies the loss identity on every panel, including ties. The optimum uses later labels for diagnosis only. The summary checks that the full steps reproduce the matched study.

The `--sides` run adds the distances from the median to the 10th and 90th percentiles to the width predictors. The summary computes the incremental value of the remaining six deciles from the paired percentage gains.

## Independent check of the two-factor ceiling

[check_ceiling.py](check_ceiling.py) uses only the public FEV group. It verifies the continuous optimum against enumeration on 40 synthetic examples and reproduces the bounded task comparison in the [original study](../icml_scout/correction_ceiling.py). It also measures how factors estimated separately by lead perform on later data. It does not import or alter the original study.

```bash
mkdir -p results/experiments/icml_routes
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B code/scripts/icml_routes/check_ceiling.py > results/experiments/icml_routes/ceiling_exact.txt
```

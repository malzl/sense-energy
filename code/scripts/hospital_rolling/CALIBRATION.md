# Local forecast postprocessing

[Study notes](../../../results/experiments/clinical_review/profiles/rolling/recalibration/README.md) · [Live matrix](../../../results/experiments/clinical_review/profiles/rolling/recalibration/matrix.csv)

Use the scoring host. No upload is needed. The live workers are persistent tmux sessions. Inspect them before restarting anything.

```bash
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
study=code/scripts/hospital_rolling
reports=results/experiments/clinical_review/profiles/rolling/recalibration
private=results/experiments/clinical_review/profiles/rolling/private/recalibration
tmux list-sessions -F '#{session_name}' | grep '^sense_'
tail "$private/queue.log" "$private/secondary.log" "$private/joint.log"
awk -F, 'NR>1 {a[$8]++} END{for(i in a) print i,a[i]}' "$reports/matrix.csv"
```

The upstream source forecasts remain in the original benchmark queue. The calibration workers use the held-out split. Daily, 12-hour and six-hour schedules reuse only actual matching issues. The four offsets are half-hours from local 16:30. Every offset is calibrated separately. A common fit across issue times would confound differences in weather vintage, context and time of day.

## Rebuild or resume

The following commands are entry points for the individual stages. Each long-lived queue runs in a separate session. The two queue managers take distinct non-blocking locks. Do not start a second copy of the joint-model, reporting or GPU workers.

```bash
.venv/bin/python "$study/check_recalibration.py"
.venv/bin/python "$study/weather_pair.py"
.venv/bin/python "$study/weather_coupling.py" --workers 5
.venv/bin/python "$study/coupling_report.py"
.venv/bin/python "$study/calibrated_inputs.py"
.venv/bin/python "$study/recalibrate.py" large c2 cpu_uni --smoke
.venv/bin/python "$study/recalibrate.py" cpu_lastweek cpu_sarima cpu_visit --offset 12 --smoke
```

- `sense_demand_recalibration` runs `nice -n 8 .venv/bin/python -u "$study/recalibration_queue.py" --workers 12`. It waits for the upstream issue and score files. Each job writes its own log named by model and offset. Use `--once` to drain ready jobs without waiting for more forecasts.
- `sense_recalibration_joint` extends the existing daily joint fit to the other three issue slots. Run the snippet below only if this separate worker needs resuming. It never includes the unverified traffic releases.
- `sense_demand_secondary` runs `nice -n 8 .venv/bin/python -u "$study/postprocess_matrix.py" --workers 5`. It applies QRF, DRN and BQN to completed PIT histories, schedules CPU reruns with EMOS temperature and publishes the full inventory. It also picks up the extra joint model. A failed subprocess has its own `post_*.log`. Fix the identified issue and rerun that single job. On the next full queue restart, existing outputs are skipped.
- `sense_temperature_calibration` runs `bash "$study/temperature_lane.sh" 0`. It waits for the original shared-card session to finish, then takes the existing host guard and lane lock. The Chronos interpreter generates the inputs and outputs. The ordinary project interpreter computes scores and conditional fits. The isolated path `emos_native` holds the new native forecasts. The original source archives stay unchanged.
- `recalibration_report.py` runs automatically in both queues, with a lock, and can be invoked separately after a completed batch. It combines only complete schedules and checks score counts against the original site archive. It produces `input_contrasts.csv` when both inputs have been evaluated for a common model, schedule and output correction. The two method columns distinguish the input-only change from the total change. All differences use shared block weights.

```bash
PYTHONPATH="$study" .venv/bin/python -u - <<'PY'
from cpu_continue import advance
from recalibrate import evaluate
from cadence_scores import run_pass
evaluate("cpu_joint")
for minutes in [720,360]:
    advance("joint", minutes)
assert run_pass(["cpu_joint"],[720,360])
for offset in (24,12,36):
    evaluate("cpu_joint",offset=offset)
PY
```

## Verification and recovery

```bash
.venv/bin/python "$study/check_postprocessing.py"
.venv/bin/python "$study/replay_calibration.py"
.venv/bin/python "$study/temperature_replay.py" cpu_control --smoke
"$HOME/fm-envs/chronos3/bin/python" "$study/temperature_native.py" temperature --check-inputs
```

The tests cover all 399 main origins and all seven horizon updates, both native grids, exact CRPS of 35 affine candidates, ties, quantile ordering, a future-label perturbation, weighted QRF leaf quantiles, ensemble dependence, daily peak and energy units, training-date cutoffs and observed residual reconstruction. The table check requires the initial history-only Chronos-3 results including the learned methods. GPU input checks require no GPU access.

The private files have one row per issue slot and model in the file inventory. The arrays inside retain block-by-site sums by lead day, quantile rank counts, the original PIT update histogram by site, lead day and time-of-day group, affine indices, training support, original scale, dates and levels. Daily base adjustments retain the full signed residual arrays. For additional issue slots and EMOS reruns the dense error arrays use local shared memory under `recalibration_errors`. The durable files contain the corresponding lookup name. The learned methods preserve scores, origins, levels, epoch identifiers and mature-block counts. Their quantiles and signed errors are reconstructed deterministically using the saved PIT histories and the native model forecast. Only the original benchmark's verified forecast objects can be read back from cloud storage. New EMOS Chronos outputs and scratch errors are volatile and would require local replay after a host restart.

```python
# Run with PYTHONPATH=code/scripts/hospital_rolling on the scoring host.
from replay_calibration import restore
levels, q_kwh = restore("large", offset=0, i=100, method="site")
# Shape is sites × 336 half-hours × native probabilities. All ineligible sites are NaN.
```

For paired verification, select the exact original issue mask. Reconstruct the reading at the associated target index locally. The signed error is forecast median minus observed kWh. Divide by the estimation mean to compare with the stored normalised residuals. Use `emos_` before the key to replay the alternative site-temperature input. Do not export readings, signed errors, thresholds, station observations, site tables, fitted parameters or identifying crosswalks.

## Isotonic calibration and within-site trajectories

The separate CPU queue in tmux session `sense_demand_dependence` uses each available original forecast and its historical verification records. The four workers run with reduced scheduling priority. A lock prevents duplicate managers. The queue checks available space before launching jobs and stops below 16 GiB. Restore only from the original forecast receipts when working copies have been evicted. Keep all measurements, intermediate data, scratch forecasts and derived errors local.

```bash
tail "$private/dependence/queue.log" "$private/dependence/report.log"
.venv/bin/python "$study/check_dependence.py"
.venv/bin/python "$study/dependence_report.py"
# Resume only if the existing manager has exited
nice -n 10 .venv/bin/python -u "$study/dependence_queue.py" --workers 4
```

A job first evaluates the three distribution corrections, one binary correction and eight ways to form trajectories for the next local date. The second pass covers each of seven elapsed 24-hour windows at the original margins. The latter uses energy over 24 hours. Every schedule requires the complete set of issue slots. The 84 source configurations predate the separate TimeXer and SARIMA order checks for the paper. These two additions have no entry in this queue.

For the narrower sensitivity comparison run the following commands after the source and next-date jobs have completed. The two isotonic variants keep exactly the same raw historical rank templates, random draws and case masks.

```bash
.venv/bin/python "$study/paired_paths.py" solar
.venv/bin/python "$study/paired_paths.py" cpu_solar
.venv/bin/python "$study/demand_copulas.py" solar --version repeat
.venv/bin/python "$study/demand_copulas.py" solar --version light_shrink
.venv/bin/python "$study/dependence_report.py"
```

The optional `isotonic_source.py` staging command takes one or more keys and materialises daily forecast copies in private shared memory on the scoring host. It is unnecessary for normal use. Dense adjusted quantiles and paths are regenerated from the original forecasts, rolling histories and seeds. Durable local files contain counts and score sums by issue block and site. No worker sends a measurement or new calibration artifact to cloud storage.

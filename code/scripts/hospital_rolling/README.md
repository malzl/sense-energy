# Hospital forecasts at six-hour intervals

[Forecast postprocessing methods and results](../../../results/experiments/clinical_review/profiles/rolling/recalibration/README.md) · [Local run guide](CALIBRATION.md)

[Current study, dates and counts](../../../results/experiments/clinical_review/profiles/rolling/README.md) · [CPU archive](CPU_RESIDUALS.md) · [Superseded pilot](PILOT.md)

The [study plan for energy, peak and minimum demand](../../../results/experiments/clinical_review/profiles/rolling/aggregates/README.md) includes the direct Chronos-3 outputs. Run `.venv/bin/python code/scripts/hospital_rolling/aggregate_plan.py` to rebuild its workbook and count eligible site and meter windows locally. This command leaves the forecast queue unchanged.

The April 2025 test and the full-history frozen-model analysis have separate score caches. The current queue contains only univariate and local covariate experiments. Run from the repository root on the same host as the private shared-memory cache. Each line in a worker block represents a separate process. Check existing sessions first.

```bash
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
study=code/scripts/hospital_rolling
reports=results/experiments/clinical_review/profiles/rolling
tmux list-sessions -F '#{session_name}' | grep '^sense_'
cat "$reports/fresh_summary.csv"
.venv/bin/python "$study/audit_time.py"
```

The current panel is built by `grid.make(False)` for the fixed 77 hospitals. The linked visit panel keeps its 2024 dates. The weather input snapshots are private local files. The [release-date correction](beds_asof.py) applies to KH03. `rebase.py` is a one-off migration of the June pilot cache for the changed cleaning threshold. Never rerun it on a live queue. No raw forecast inputs or site-level results belong in publication assets.

## Workers

```bash
.venv/bin/python "$study/cpu_residuals.py" --workers 12
.venv/bin/python "$study/cpu_continue.py" --workers 12 --wait
.venv/bin/python "$study/cadence_scores.py" --cpu --minutes 1440 720 360 --watch
.venv/bin/python "$study/cadence_scores.py" --minutes 1440 720 360 --watch
.venv/bin/python "$study/cadence_scores.py" --period full --minutes 360 --watch
.venv/bin/python "$study/site_forecasts.py" --watch
.venv/bin/python "$study/study_progress.py" --watch
.venv/bin/python "$study/forecast_store.py" --watch
bash "$study/shared_card.sh" 0
bash "$study/shared_card.sh" 1
```

The two card wrappers wait for the exclusive booking to end, then use the machine's GPU guard and card lane. They yield to other users. Each GPU saves each issue atomically. The dispatch order is the complete daily test, remaining twice-daily issues, remaining six-hourly issues, then earlier frozen-only history. The daily checkpoint also contains seven local-date forecast heads for Chronos-3. Each test model uses identical issue times. No model selection uses test results.

Before using shared memory after a reboot, recover the weather snapshots and forecast cache using the local private archive. The CPU replay is documented separately. To reconstruct a single previously uploaded issue locally, pass its key, cycle anchor and half-hour offset to `forecast_store.restore(*forecast_store.connect(), key, b, d)`. The return value contains q, probabilities, origin, revision and any daily predictions. The cloud object contains only model predictions. Its association to dates and rows is local. The uploader uses the `eomer-nicolas` profile and an isolated boto3 installation at `private/s3env`. If the AWS session expires, run `aws login --profile eomer-nicolas` on the host. The worker keeps the forecasts in local RAM and retries automatically. Keep the private receipts and output key. These files are essential for recovery. No permissions are granted to the public.

For validation, check `fresh_progress.csv` and `private/logs/april_*` before citing results. The visit and main panels remain separate. The annual split assertions, history masks, weather bounds, visit release and clock transitions are in [audit_time.py](audit_time.py). [site_forecasts.py](site_forecasts.py) checks observation counts and dates again for every model before building the private site tables.

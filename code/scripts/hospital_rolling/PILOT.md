> **Superseded pilot.** These notes and commands refer to the June 2025 split, the exploratory sample and an expired reservation. Use the [current study](README.md) for all comparisons. Do not run these commands against the April panel.

# Hospital forecasting queue

See the [study record](../../../results/experiments/clinical_review/profiles/rolling/README.md) for the estimands, residual conventions, cohorts and limitations. All paths below start at the repository root. Results go to `results/experiments/clinical_review/profiles/rolling`. Arm definitions live in [models.py](models.py), [extensions.py](extensions.py), [hierarchy.py](hierarchy.py) and [frozen.py](frozen.py). The queue is a dated run and has a UTC cut-off in [grid.py](grid.py). The GPU allocation ends on 22 December 2026 at 10:53 UTC.

## Check the running jobs

The jobs run on the host. A sandbox can have a separate mount for /dev/shm. Read the compact tables in the working tree from either environment. The two progress files are updated by the summary worker. An unstarted arm remains in the queue. The original day-one native replay writes to the older v2 archive and is tracked separately. The following checks are read-only.

```bash
root=results/experiments/clinical_review/profiles/rolling
tmux list-sessions -F '#{session_name}' | grep '^sense_'
tail -n 2 "$root"/private/logs/{cpu,strict,hierarchy,scores,gpu0,gpu1,native_scores,valid_shap,groups}
tail -n 1 results/experiments/hospital_forecast_v2/logs/native_day1_103{,_gpu0}.log
df -h /dev/shm
```

A basket is one sequence of decisions starting at 16:30 local time. Each complete day stores the scores of six update rules. Raw frozen forecasts remain in RAM per issue. The CPU score checkpoints store sums and counts. Keep these files until the last summary has run. The file names contain only arm and index values. Do not copy the host cache, roster, raw site forecasts or logs into publication assets. The private invalid-pilot directories are never read by the workers.

## Inputs and checks

Use one numerical thread per process. All CPU experiments use `.venv/bin/python`. Dynamical runs with `~/site-agent/.venv-dyn/bin/python`. GPU inference uses `~/fm-envs/chronos3/bin/python` with the already cached checkpoints. The coverages and score audit can be repeated independently.

```bash
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
study=code/scripts/hospital_rolling
.venv/bin/python "$study/grid.py"
for source in tigge ifs local; do .venv/bin/python "$study/archives.py" "$source"; done
.venv/bin/python "$study/verify.py"
.venv/bin/python "$study/extensions.py" --check
.venv/bin/python "$study/hierarchy.py" --smoke
```

The temperature and sunlight inputs come from the public S3 Icechunk dataset. Use the same host RAM mount for streaming and fitting. The first call downloads four dates. The second skips previously read dates. The original GRIB check is optional and read-only with respect to the ensemble. It records errors if the public mirror cannot serve an individual byte range. The reducer ignores missing members in the two fluxes and checks the minimum number of valid members. The final audit checks each date, split and variable separately.

```bash
~/site-agent/.venv-dyn/bin/python "$study/stream.py" --smoke
~/site-agent/.venv-dyn/bin/python "$study/stream.py"
.venv/bin/python "$study/week.py"
.venv/bin/python "$study/weather_check.py"
.venv/bin/python "$study/recover.py"
```

## Workers

Each command below represents one separate host job. The current workers are already scheduled. The commands document a restart within the reservation. Use only one instance of a CPU job. The jobs recognise completed files. Weekly histories are constructed from past readings. Lag lookup explicitly masks dates before the start of the panel. The window tests alter inaccessible readings to verify the mask.

```bash
.venv/bin/python "$study/run.py" --workers 25
.venv/bin/python "$study/extensions.py"
.venv/bin/python "$study/extensions.py" --shap
.venv/bin/python "$study/hierarchy.py"
.venv/bin/python "$study/diagnostics.py"
.venv/bin/python "$study/native_scores.py"
.venv/bin/python "$study/summarise.py" --watch
.venv/bin/python "$study/subgroups.py"
.venv/bin/python "$study/visits_ci.py"
CUDA_VISIBLE_DEVICES=0 ~/fm-envs/chronos3/bin/python "$study/dispatch.py"
CUDA_VISIBLE_DEVICES=1 ~/fm-envs/chronos3/bin/python "$study/dispatch.py"
```

Each GPU worker waits for the corresponding day-ahead job to leave and for less than 1,000 MiB in use. The checks include shared-memory headroom, one visible device, a per-model and date lock, and the time remaining before handback. The first case of each setting is checked against the public prediction API. Cross-learning batches contain a single issue and group. Both ordinary and rotating panels can reuse an issue. An arm with an exception is logged for review and skipped by that worker. Check the log before using results. A complete grid needs more GPU time than this reservation. A later reservation would require updating the dated stop time, then resuming from the same host cache.

## Scope of interpretation

- Temperature and sunlight can now be tested through day seven. The original fixed-issue comparison remains a separate experiment. It used the older short archive and its own historical example.
- The fitted models use calendar and lagged covariates according to the comparison. The native Chronos design covers a selected set of scientifically meaningful inputs, contexts and groups. The tree and frozen-model grids differ. The statistical grouped comparison uses one autoregressive base, with cases defined by complete meters at the scored node.
- The nominal week uses all 336 half-hourly steps in the scoring code. The rolling summary stores each lead. Intervals for bands, aggregate days and paired changes use common 14-day time weights. No seasonal or event ranking should be made from an incomplete sample.
- The annual footfall comparison assumes daily totals for yesterday are available at issue. The operational release time is unknown. Dates in 2024 are separate from the main 2025–26 evaluation. The series are linked to sites and must stay private.

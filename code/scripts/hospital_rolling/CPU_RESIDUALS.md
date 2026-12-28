# Fresh CPU forecasts and residuals

The current nonspatial study covers 32 configurations for 77 sites (399 eligible dates) and three configurations for the 31-site visit panel (61 eligible dates). `cpu_residuals.ARMS` gives the full list. The earlier `combined` design includes spatial predictors and is excluded. Each forecast has 103 quantiles. The CPU learners obtain these from validation errors or kernel distributions.

The main estimation period runs from 1 June 2023 to 30 January 2025, validation from 1 February to 30 March 2025 and testing from 1 April 2025 to 8 May 2026. A one-day embargo separates estimation from validation and validation from testing. The first 16:30 forecast is issued on 31 March. Scoring begins at midnight on 1 April. Normalisation uses only the estimation window. The separate 2024 visit periods are unchanged.

## Saved records

All records are private. The base path is `results/experiments/clinical_review/profiles/rolling/private`. Keep the main and visit panels, existing covariate files, estate inputs, `beds_asof.npz` and the verified weather snapshots `main_weather.npz` and `visit_weather.npz` alongside the fitted factors. The latest forecasts use local weather forecasts available at issue. Weather publication by 08:00 UTC is assumed.

Each file under `cpu_residuals/<arm>/` contains only the newly added issue times. Combine successive files to obtain each cadence.

| File | New offsets in half-hours from local 16:30 | Local issues added |
|---|---|---|
| `daily.npz` | 0 | 16:30 |
| `12h.npz` | 24 | 04:30 next day |
| `6h.npz` | 12, 36 | 22:30 and 10:30 next day |

- `error[date, offset_index, site, lead_index]` stores signed float32 errors. Positive means that the forecast median exceeds observed demand. The dimensionless value is the difference of the two site-normalised quantities. Multiply by `scale[site]` for kWh per half-hour and by twice that factor for mean kW.
- `anchors[date] + offsets[offset_index]` identifies a panel row. `wall_ns` and `utc_ns` give the corresponding local and UTC issue stamps indexed by date and offset. A row is labelled by the interval start. Lead index zero predicts the first unobserved half-hour. Lead index 335 ends seven days later.
- A missing residual indicates an ineligible history at that issue, a missing reading, a target outside the test period, or a clock-change exclusion. No truth is filled. The eligible date roster is unchanged. History eligibility is evaluated only at the actual issue.
- `model_<anchor>.npz` holds the fitted factors for reconstruction, including the 103 probabilities. These files contain calibration arrays and, as applicable, estimator parameters, LightGBM model text or kernel quantile tables. The expanding-window model retains each successive fit.

Every fit is reloaded and compared to its original 103-level forecast. The scorer also checks the residual mask on every issue and validates a sample of CRPS values by independently integrating the squared CDF errors in observation space. The shortened estimation period supersedes the earlier pilot, whose score archives are never used. Two inputs required corrections.

- A complete local visit total is assumed to arrive at 16:30 the following day. The `visits` and `stale` fits, validation and evaluation all use this release boundary. The original pilot used an earlier release for morning training cases. The new models check all 48 issue slots against all 384 target offsets. The `visit` baseline receives no visit data.
- Between 26 November 2025 and 19 February 2026 a late revision of an older quarter had displaced the latest available quarter in the pilot. The `beds` arm uses the September 2025 quarter throughout that interval. Both fields are verified against the values preceding the revision.

The new evaluation scores the fresh issues directly. The shared scorer retains per-site CRPS, interval width, coverage flags and errors in private host RAM under the `cpu_<arm>` key.

## Read or reproduce one issue

Run from the repository root using the CPU environment. The code below needs no RAM cache.

```python
import sys
import numpy as np

sys.path.insert(0, "code/scripts/hospital_rolling")
from cpu_residuals import DIRECTORY, Replay, error
from grid import P

arm = "calendar"
fit = Replay(arm)
with np.load(DIRECTORY / arm / "daily.npz") as f:
    b = f["anchors"][2]
    u = f["offsets"][0]
    saved = f["error"][2, 0]
q = fit.forecast(b, [u])[0]
np.testing.assert_array_equal(error(fit.a, b, q, u), saved)
assert q.shape == (len(fit.a["scale"]), 384, len(P))
q_week = q[:, :336]  # site, half-hour, probability
```

The extra steps permit separate verification of all seven local calendar dates after 16:30. Reuse the original code, numerical environment and inputs for exact replay.

## Backfill and recovery

Run each command with the CPU virtual environment on the host. One numerical thread per process preserves reproducibility. Use an empty, private host RAM directory for the new score files and keep completed fitted parameters alongside the input panel for future replay.

```bash
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
study=code/scripts/hospital_rolling
.venv/bin/python "$study/cpu_residuals.py" --workers 12
.venv/bin/python "$study/cpu_continue.py" --workers 12 --wait
.venv/bin/python "$study/cadence_scores.py" --cpu
```

The continuation waits for every daily archive and processes 12-hourly issues before six-hourly issues. It reuses existing checkpoints on restart. Use `--through 720` to stop after the 12-hourly stage. After losing volatile checkpoints, prepare the same private host RAM directory and run `cpu_continue.py --workers 12 --restore-cache` to regenerate the missing scores from the factors. Matching archived residuals are checked before restoring the scores. Both CPU scripts accept `--smoke --only latest calendar` for short local checks of the fitted factors, masks, and issuance times. The continuation smoke test requires the corresponding daily archives.

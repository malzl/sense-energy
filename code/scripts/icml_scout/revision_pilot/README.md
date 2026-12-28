# Do forecasts use added information efficiently? (pilot of 25 December 2026)

Processor only, no model is run. Input: the signed median errors that the rolling seven-day
benchmark keeps for every issue, site and lead (`results/experiments/clinical_review/profiles/rolling/private`),
and the issued temperature archive beside them (`main_weather.npz`: control run, ensemble mean and spread).

For a forecast without an input (median `m_c`) and the forecast with it (`m_f`), the best forecast on the
line between them is `m_c + lam (m_f - m_c)`. A forecaster that uses the input efficiently has `lam = 1`;
`lam < 1` means that it moved too far. `MSE_c - MSE_f = mean((m_c - m_f)^2) (2 lam - 1)`.

| Script | What it does |
|---|---|
| `load.py` | reads the errors into `[date, issue offset, site, lead]` and caches them in `REVISION_CACHE` (private, outside the repository) |
| `revise.py cov a:b ...` | `lam` by lead day for two configurations at the same issue (for example `flag:temperature`) |
| `revise.py upd k key ...` | `lam` for the same configuration issued `6k` hours later, and the correlation of successive revisions |
| `signs.py` | the same two questions with a sign statistic (share of later medians above the truth after an upward against a downward revision) |
| `reliability.py` | slope of the realised temperature anomaly on the issued one, by lead, for the control run and the ensemble mean |
| `mechanism.py a b` | `lam` by disagreement between control run and ensemble mean, and a correction that needs no fitting |

Intervals: 999 draws of 14-day blocks of issue dates. Outputs (aggregates only): `results/experiments/icml_scout/revision_pilot/`.

Run from this folder with one thread:

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    ../../../../.venv/bin/python revise.py cov flag:temperature large:flag

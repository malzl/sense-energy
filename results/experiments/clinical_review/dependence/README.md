# What determines the accuracy of daily peak forecasts?

This retrospective analysis uses the same Chronos-3 Large forecasts with calendar and issued temperature as the clinical study. It isolates the choice of dependence model, the upper limit on the half-hourly quantiles and the number of paths. See the [diagnostic figure](../calibration/peak_diagnostics.pdf) and the separate [calibration check](../calibration/README.md). No manuscript files were changed.

## What the different assumptions change

For a fixed set of marginal forecasts, a day with one unusually high half-hour can exceed the daily prediction interval. At individual half-hours, observed imports exceeded the forecast 95th percentile on 4.44% of occasions (95% interval 4.23–4.66%). Across the day, the observed peak exceeded the largest of the 48 forecast 95th percentiles on 14.25% of occasions (13.64–14.95%). If each path stops at the 95th percentile for each half-hour, **any** joint distribution on those paths misses at least that fraction of peaks above the nominal 90th percentile. The nominal upper miss rate is 10%. This bound applies before any subsequent adjustment to the peak distribution.

All rows below use 21,240 complete site-days at 77 sites. The target coverage is 80%. Below and above give the shares of observed daily peaks outside each end. Width and continuous ranked probability score (CRPS) are percentages of mean half-hourly imports during estimation, with equal weight per site.

| Dependence | Upper tail | Paths | CRPS | Coverage (%) | Below (%) | Above (%) | Width |
|---|---|---:|---:|---:|---:|---:|---:|
| Independent half-hours | Capped | 28 | 17.399 | 42.10 | 40.81 | 17.09 | 26.27 |
| Six-hour blocks | Capped | 28 | 13.793 | 63.14 | 18.95 | 17.91 | 38.95 |
| Full historical days | Capped | 28 | 13.334 | 69.93 | 12.02 | 18.05 | 43.59 |
| Full historical days | Normal | 28 | 13.275 | 76.66 | 12.44 | 10.90 | 54.51 |
| Full historical days | Exponential | 28 | 13.333 | 77.78 | 12.50 | 9.72 | 57.12 |
| Full historical days with finer ranks | Normal | 280 | 13.370 | 79.69 | 12.08 | 8.23 | 61.88 |

Preserving the ranks within each historical day reduces misses below the interval from 40.81% to 12.02%. The remaining errors above the interval respond to the upper tail. With the same 28 ranks, the normal extension increases coverage by 6.72 percentage points (6.33–7.12) and width by 25%. CRPS changes by −0.058 points (−0.113 to −0.004). The exponential extension increases coverage by 7.85 points (7.40–8.29), with a CRPS change of −0.001 (−0.066 to 0.065). At 280 paths the normal extension gives near-nominal total coverage, but still misses more peaks below the interval than above. Compared with 28 capped paths, CRPS changes by +0.036 (−0.045 to 0.119).

## How much of the day must stay together?

We retained the observed dependence within successive time blocks and shuffled the historical days independently between blocks. The proportion of the improvement in CRPS is the reduction relative to independent half-hours divided by the reduction for full days. Each bootstrap draw recomputes the ratio of the two differences in average score. The numerator and denominator use the same marginal quantiles.

| Hours per block | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Share of improvement (%) | 36.4 | 64.1 | 75.2 | 83.2 | 88.7 | 93.5 | 92.0 | 100 |

With six-hour blocks the share is 88.7% (87.2–90.6%). The score still exceeds the full-day score by 0.459 (0.344–0.572), and coverage is 6.79 percentage points lower (6.29–7.33). Displacing the boundaries by one to five hours gives shares from 86.1% to 89.1%. The first and last blocks then have fewer than six hours. The eight-hour and twelve-hour partitions place different boundaries within the day. The comparison cannot identify a unique duration of dependence. The share is 89.4% for the normal extension, 89.5% for the exponential extension and 90.0% (88.4–91.7%) for capped paths in the earlier archive.

## Gaussian copula

For each half-hour, we transformed the ranks of the errors on the 28 previous complete days into normal scores at midpoint probabilities. We calculated the 48 by 48 sample correlation matrix of these scores and added 1e−10 to the diagonal for the Cholesky factorisation. We drew joint normal vectors and ordered the forecast quantiles at each half-hour by the simulated ranks. The Gaussian and empirical methods therefore receive exactly the same margins. The alternatives use oracle approximating shrinkage towards the identity (mean weight 32.8%), a fixed correlation matrix for the same site from the earlier year or a 50:50 average of the earlier and rolling matrices.

Among these variants the rolling Gaussian model has the lowest CRPS for capped paths. With 28 paths it scores 13.628, an excess of 0.294 (0.198–0.394) over the historical ranks. With 280 paths the corresponding scores are 13.441 and 13.327, an excess of 0.114 (0.036–0.196). The difference narrows when the marginal grid is finer. With 280 paths and normal extensions the excess is 0.154 (0.053–0.271). These contrasts apply to the specified rank forecasts and sample sizes.

## Design and reproducibility

* Test archive from 1 June 2025 to 8 May 2026. After 28 prior complete days, the scored interval starts on 30 June 2025 and covers 311 dates. The earlier archive from 1 June 2024 to 30 May 2025 yields 23,640 cases on 333 dates. Eligibility, site selection and score scales are those of the existing study. The earlier sample is a retrospective check and overlaps the estimation period.
* We excluded clock changes and incomplete target days. At 16:30 on day D−1, the most recent complete donor date is D−2. For each half-hour the error is the observation minus the forecast median divided by the greater of the 80% interval width and 1% of the site scale. Ties use chronological order. Each historical day supplies the ranks at all 48 half-hours.
* We interpolated the 13 available marginal quantiles linearly and held the lower tail constant. For probability p above 0.95, let d be the difference between the 95th and 90th percentiles. The normal extension adds d times [z(p) − z(0.95)] / [z(0.95) − z(0.90)] to the 95th percentile, where z is the standard normal quantile. The exponential alternative adds d times log[0.05 / (1 − p)] / log(2). Neither requires fitting to outcomes. Only one of the 28 midpoint probabilities changes, at p = 0.982143. The observed half-hourly exceedance rate there is 1.83% (1.72–1.96%) for the normal extension and 1.59% (1.49–1.70%) for the exponential extension, against 1.79% nominal.
* For 280 historical paths, each of the 28 ranks occupies ten consecutive subranks at each half-hour. We permuted those ten subranks independently within donor day and half-hour. This gives a finer grid with the same 28 donor days. For each method we took the maximum over half-hours in each path, then interpolated the ordered maxima back to the original 13 probabilities. The CRPS integral always uses piecewise linear interpolation with constant endpoints on the **final peak** distribution. Only the half-hourly inputs differ in upper-tail treatment.
* At 28 paths we averaged losses across eight randomisations for shuffled blocks and Gaussian simulations. The 280-path checks use one randomisation per case. The bootstrap holds the simulated forecasts fixed. We sampled non-overlapping 14-day calendar blocks jointly across sites, anchored on 1 June, with 3,999 paired draws. We excluded draws missing any site. The 2.5th and 97.5th percentiles give the reported intervals. Seven-day and 28-day estimates are also supplied. Inference is conditional on the observed sites and forecasts. Comparisons are exploratory with no multiplicity correction.

From the repository root, run the following in sequence with the local project environment and the hospital forecast archive.

```bash
.venv/bin/python results/experiments/clinical_review/dependence/simulate.py
.venv/bin/python results/experiments/clinical_review/dependence/evaluate.py
```

The check in evaluate.py reproduces 48 estimates and interval endpoints from the four archived controls within 1e−7. Use period = test and block = 14 in [scores.csv](scores.csv), [pairs.csv](pairs.csv), [recovery.csv](recovery.csv) and [diagnostics.csv](diagnostics.csv). The block column is the duration of a bootstrap block in days. Model labels count half-hours within the day. Differences in pairs.csv subtract the reference. The two local NPZ files contain restricted site-day data and should stay private. The case field indexes the eligible test rows in cases/d01.parquet or rows of inputs/confirm.parquet, starting at zero. The day field starts at zero on 1 June of each archive. The site field is the roster index j. Each q_ array has axes case, optional repetition and quantile.

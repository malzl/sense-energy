# Chronos-3 on hourly and daily meter readings, blended with the half-hourly forecast

Written by `code/scripts/hospital_forecast/chronos3_temporal.py` (predict, collect, score).
Figures and slide values: `results/briefings/hospital_forecasting_deck/figures_temporal_blend.py`.

Question: does a Chronos-3 forecast made on temporally aggregated readings (hourly sums, daily
totals), split back into half-hours, improve the native half-hourly Chronos-3 forecast, alone or
blended with it? This is the temporal-hierarchy idea (Athanasopoulos et al., 2017, IJF 33(1),
60-74, doi:10.1016/j.ijforecast.2016.07.004; MAPA: Kourentzes et al., 2014, IJF 30(2), 291-302,
doi:10.1016/j.ijforecast.2013.09.006).

## What was run

7 December 2026, CPU only (no GPU was free), nice 19, at most 6 threads in total.

- Pilot, lead 1, 32 site-days, 6 threads, box load about 35 on 40 cores: Chronos-3 Large on
  hourly sums took 12.5 s per site-day, Chronos-3 Base 4.7 s. All 5,038 site-days of one lead
  would take about 17.5 h (Large) or 6.5 h (Base), against a budget of about 2.5 h for all the
  compute. Scaled down in the order agreed: Base instead of Large; leads 1 and 14 only; a fixed
  subset of whole test dates (every fifth test date and 11 June 2025, the example day: 15
  dates, 1,089 site-days for each lead).
- Hourly run: 3 shards of 2 threads. Work units are (date, lead) in a spread order (first the
  June dates, then the dates farthest in the calendar from those already done), so that the run
  could stop at the budget with whole dates at both leads. About 20 s per site-day and shard at
  a box load of about 75, then about 9 s at a load of 10 to 20. The load rose again to about 40
  at 12:00, so the run stopped after three dates per shard (9 dates for each lead); the
  fourth dates were not complete.
- Raw chunks stay in `raw/dXX/base_k{2,0}_s*_chunks/` (a restart of `predict` skips the rows
  already there; `collect` keeps only whole dates).
- Daily run: 3 shards of 2 threads, about 1.2 s per site-day and shard.
- Scored: the whole dates that both runs completed at both leads (protocol.json lists them).
- Not run (no time): hours aligned to the issue time (ending at 16:30, which keeps the newest
  reading), two-hour blocks, Chronos-3 Large.

## Result (9 whole test dates, 651 site-days for each lead, all 77 sites)

Site-scaled CRPS change against the native half-hourly Chronos-3 Base forecast, in points of
the site mean, with paired 95% intervals (999 draws of 14-day date blocks; 8 blocks). The native
forecast scores 8.45 one day ahead and 11.36 at 14 days.

| Forecast | 1 day ahead | 14 days ahead |
|---|---|---|
| Hourly, split by the half-hourly shares | +0.13 (+0.09 to +0.18) | +0.05 (-0.12 to +0.26) |
| Hourly, split by the past profile | +0.37 (+0.30 to +0.45) | +0.20 (+0.03 to +0.40) |
| Half-hourly, scaled to the hourly level | +0.16 (+0.08 to +0.23) | +0.05 (-0.05 to +0.19) |
| 50/50 mean with the hourly split | +0.02 (+0.00 to +0.04) | -0.01 (-0.10 to +0.09) |
| 50/50 mean with the hourly-scaled | +0.04 (+0.00 to +0.07) | -0.01 (-0.07 to +0.06) |
| Weight from earlier dates (hourly split) | -0.00 (-0.01 to +0.00) | +0.02 (-0.06 to +0.12) |
| Daily total, split by the half-hourly shares | +1.38 (+0.79 to +1.96) | +1.01 (+0.62 to +1.56) |
| Half-hourly, scaled to the daily total | +0.91 (+0.28 to +1.44) | +0.38 (+0.15 to +0.91) |
| 50/50 mean with the daily-scaled | +0.21 (-0.18 to +0.49) | +0.08 (-0.05 to +0.33) |
| Clock hours: hourly forecast against summed half-hours | +0.08 (+0.04 to +0.13) | +0.00 (-0.17 to +0.20) |
| Clock hours: 50/50 mean | -0.00 (-0.02 to +0.02) | -0.03 (-0.12 to +0.07) |

No derived forecast or blend was clearly better than the native forecast at either lead. One day
ahead, every hourly form was worse or equal (the hourly context lacks the reading of 16:00 to
16:30); at 14 days the differences are within about 0.1 points and the intervals include zero.
The daily totals were clearly worse alone and not better in a blend. The hourly median was within
2% of the sum of the two native half-hourly medians for 69% (1 day) and 68% (14 days) of hours,
so the hourly run adds little that the half-hourly run does not have. The split forecasts are
too narrow: 80% coverage fell from 84% to 82% (hourly) and to 68% (daily) one day ahead. The
weights chosen on earlier dates were 0 to 0.1 one day ahead and up to 0.7 at 14 days (from the
June dates), with no gain. The daily run alone on its 11 whole dates gives the same picture
(`scores/base_daily_only_*.csv`).

## Design

- Model: Chronos-3 Base (amazon/chronos-3-base, revision
  82143e8cca0640097599f53020829e66423e1f20), CPU, float32, `cross_learning=False`, the 103
  native quantile levels. Reference: the native half-hourly Chronos-3 Base forecast with 32,768
  half-hours of context (`chronos3/native/dXX/chronos3_c32768.npz`) on exactly the same cases.
- Hourly values: the sum of the two half-hours of a clock hour. Blocks follow the local clock
  from the target midnight (UTC rows are consecutive half-hours and local midnight is a whole UTC
  hour, so the grid is the same on clock-change days). An hour with a missing half-hour is
  missing (Chronos masks missing values). The context holds only complete hours that end at or
  before the last reading at issue (16:00 to 16:30 local), so the reading of 16:00 to 16:30 is
  not used.
- Daily values: local-day totals (46, 48 or 50 half-hours); a day with a missing half-hour is
  missing. The context ends with the day before the issue day.
- Context: the calendar span of the native 32,768 half-hours: 16,384 hours or 682 days.
- Disaggregation to half-hours (quantile by quantile):
  - `share`: each half-hour's share of its block in the native half-hourly median (exact when
    the halves are perfectly dependent);
  - `profile`: shares from the site's mean of the same half-hour on the four latest same
    weekdays that had ended before the issue;
  - `level`: the native half-hourly quantiles scaled by (block median of the aggregated forecast)
    / (sum of the native medians over the block).
- Blends: `_avg` is the 50/50 mean of quantiles with the native forecast; `_rolling` takes the
  weight (0 to 1 in steps of 0.1) with the lowest site-scaled CRPS on the earlier scored test
  dates whose readings had ended before the issue day, and the native forecast (weight 0) when
  there are fewer than four such dates.
- Scores: `engineered_scores.SitePanel` on the 13 quantile levels of `spatial.LEVELS`
  (site-scaled CRPS and MAE of the median in % of the site mean, coverage of the 80% range).
  Paired 95% intervals: 999 bootstrap draws of 14-day date blocks. Hourly targets: the sum of
  the two half-hours of each clock hour; the native reference is the sum of the two half-hourly
  quantiles at the same level (exact for perfectly dependent halves).

## Files

- `raw/dXX/base_k2.npz`, `base_k0.npz`: row (test row), levels (103), raw and sorted forecasts
  of each target slot's block (cases x 50 x 103), inside, offset, k, context, dates.
- `dXX/base_<forecast>.npy`: half-hourly grids on the 13 levels in benchmark-grid shape
  (full test manifest x 50 slots x 13), NaN where not forecast.
- `scores/base_scores.csv`, `base_paired.csv`, `base_weights.csv`: all forecasts on the cases
  that both runs cover (hourly and daily), at leads 1 and 14; `protocol.json`: the run facts.
- `scores/base_daily_only_*.csv`, `protocol_daily_only.json`: the daily run alone, on all of
  its whole dates (`score --variants daily --tag _daily_only`).
- Grids saved for each run: `_share` (split by the half-hourly shares), `_share_avg` (50/50
  with the half-hourly forecast), `_share_rolling`, `_level`, `_level_avg`.

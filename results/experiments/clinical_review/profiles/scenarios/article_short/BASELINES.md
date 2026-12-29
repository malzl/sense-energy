# Stronger LightGBM and kernel density (plan, 29 December 2026, saved 13:08 UTC, before any new test score)

Reason: an outside review found LightGBM small (90 trees, no site identity, one temperature value) and the kernel density of Table 1 without
recent weights, although the supplement has a better one. The reviewer had tried larger models on 40 test issues; these scores are not used here.

- Same test as Table 1: 77 sites, 399 daily issues at 16:30, 336 half-hours, 9,584,082 readings, same inputs for each comparison.
- Fit on 1 June 2023 to 30 January 2025. Choose on 1 February to 30 March 2025 only (daily issues at 16:30 with all seven days inside the period).
  Rule: lowest mean CRPS (% of mean demand, equal weight for the 77 sites). One choice for each set of inputs. No second round after the test.
- **LightGBM** (absolute error, relative demand as before). Grid: site identity no/yes; size 90 trees with 31 leaves (published), 400 with 63, 1,000 with 127
  (the larger two with 1,000,000 instead of 320,000 random training rows); with temperature: one value (published) or also the mean of the 24 hours
  around the target, its difference from the week before issue and degrees above 16 and 20 and below 12 and 4 deg C relative to that week.
  Distribution: errors of the validation period by site and lead time (published), or nine quantile models with the chosen size.
  The error quantiles are tested across the two months (errors of February for March and the reverse), so no error scores itself.
- **Kernel density** (Arora and Taylor 2016): readings of the last 52 weeks, relative to the week before issue at the same lead time; weekly decay
  0.6 to 1, weight of other day types 0 to 0.3, weight of the two neighbouring half-hours 0 or 0.5, bandwidth 0.02 to 0.13 (log scale); one choice
  for each day after issue. Meter readings only, no holidays.
- Reported in any case, also if the new models are worse or if the temperature effect changes. The published rows are reproduced first with the same code.
- Then the same LightGBM settings for the other inputs (irradiance, air pollutants, pollen, beds, visits) and for the extreme seasons.

## Outcome (29 December 2026, 16:20 UTC)

Weekly CRPS in per cent of mean demand, 77 sites, 399 issues, 9,584,082 readings (visits: 31 sites, 61 issues, 582,157 readings).

| Method | Initial | Selected | Setting |
|---|---|---|---|
| Kernel density | 18.94 | 13.04 [12.45, 13.84] | one combination for each day after issue |
| LightGBM, meter readings | 12.87 | 11.51 [11.04, 12.16] | nine quantile models, 1,000 trees |
| LightGBM, calendar | 12.49 | 11.11 [10.67, 11.68] | nine quantile models, 400 trees |
| LightGBM, temperature forecast | 12.50 | 10.92 [10.52, 11.44] | nine quantile models, 1,000 trees |

- Chronos-3 Large with meter readings (9.99) is still better than each of LightGBM, TimeXer and kernel density at all 77 sites.
- The temperature forecast now helps LightGBM: -0.18 [-0.26, -0.11], 64 sites (initial settings: +0.01 [-0.03, 0.05]).
- Added after the test scores were known: calendar with 1,000 trees 11.07; the temperature effect is then -0.14 [-0.20, -0.09], 59 sites.
- Other inputs: irradiance -0.06, air pollution +0.10, pollen +0.05, beds +0.17, all three +0.23, earlier visits +0.06.
- Extreme seasons: hottest days +4.4 % (initial 3.0), coldest days +5.8 % (initial 3.2). Resilient share with six models 21 % in both cases.
- The first issue (31 March 2025) has readings before the test start; they are stored but not scored, as in the published test.
- `fast_trees.py` evaluates the trees about twice as fast as LightGBM; whole forecasts are equal (largest difference 0).

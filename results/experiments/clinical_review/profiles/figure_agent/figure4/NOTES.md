# Figure 4, first proof: record for review

Brief: `../forecasting.md`, section 1 ("How far ahead can we forecast grid demand?"), with the shared
rules of `../README.md`. Working copy only: `profiles/revision`, the draft's `focused/figure_code`
(code and cache) and the other proof folders are unchanged. No model was fitted or run. Everything
below is rescored and resampled from the archived 13-level test forecasts of the v2 benchmark.

## Files and build

| | |
|---|---|
| `_fig4.py` | scoring recipe, block bootstrap, names, colours, shared layout |
| `fig4_scores.py` | scores every lead into `cache/`, asserts all published numbers, history check; writes `checks.json` |
| `fig4a_lead.py` … `fig4d_reliability.py` | one script per panel; `out/` holds a print-size PDF, a 600 dpi PNG and the plotted data (CSV) |
| `build_proof.py` | runs all of the above, then sets the panels in a temp copy of `profiles/revision` |
| `proof/` | `main.pdf`, `figure4_page.pdf` (A4, print size), `figure4_page.png` and `_grey.png`, `figure4_current_vs_proof.pdf` (A3, current page 8 beside the proof) |

Run with `nice -n 19 .venv/bin/python …/figure4/build_proof.py`.

The build replaces only the three panel rows and the caption of the `fig:benchmark` float. The
caption is a placeholder of the current caption's measured height: 14 lines, 145.3 pt from first
to last baseline.

Result: no overfull box and no missing panel. Figure 4 stays on page 8, as now, and the article
stays at 22 pages, as now.

Layout:
- a: full width, 168 × 58 mm.
- b, c and d: one row of thirds, 54 × 74 mm each, with common margins so their axes align.
- Fonts: Liberation Sans, 7 pt labels and keys, 6.5 pt ticks.
- Colours: the draft's role colours (`_nature.ROLE`) and service-group colours and shapes.

## Common definitions

- **Score:** CRPS of the piecewise-linear 13-quantile function with constant tails
  (`score.crps13`), on the eligible test cases of each lead (`score.test_cases`, `score.Panel`).
  - Only original readings are scored, and clock-change days are excluded.
  - Each half-hour's score is divided by the site's fixed pre-test mean half-hourly import
    (`roster.scale_kwh`). This is "% of mean grid demand" on the axes.
  - Scores are averaged within site, then over sites with equal weight.
- **Sample:** 77 sites in 18 trusts; test period 1 June 2025 to 8 May 2026; 340 target days.
  - Scored half-hours: 1,199,016 at day 1, 1,198,712 at day 2 and 1,197,815 at day 7.
- **95 % confidence intervals:**
  - Method: 3,999 resamples of the 25 common 14-day calendar blocks (multinomial weights, seed 413,
    as in `score.Panel.paired`). The same draws are used for every site and model at a lead.
  - Pointwise interval for a mean (a): resamples that model's block sums.
  - Paired interval (b, c): resamples the block sums of the difference.
  - They are conditional on the fitted models and observed sites. They are distinct from the
    80 % predictive intervals in d and the table.
- **Difference direction (b, c):** comparator minus Chronos-3 Large with 32,768 half-hours of meter
  readings alone, in percentage points. Positive values favour Chronos-3 Large. The opposite of the
  Fig. 6 "gain" convention in the brief.

## Panels

**a. Mean CRPS by target day.**
- **Forecasts:** weighted mean over eight weeks; kernel density with holidays as Sundays; LightGBM
  refitted every 28 days (52 weeks and calendar); Chronos-3 Large with meter readings alone.
- **Marks:** isolated means with pointwise 95 % intervals at days 1, 2 and 7, the archived leads.
  Days 3–6 are drawn as an empty axis with no line.
  - Models are offset by ±0.06 and ±0.18 days so their intervals stay apart. The order runs simple
    to complex.
  - Direct labels in black at the day-7 means are spread to at least 2.9 mm apart, keeping their
    order. They replace a key.
- **Values, mean (95 % interval):**

  | Forecast | Day 1 | Day 2 | Day 7 |
  |---|---|---|---|
  | Weighted mean over eight weeks | 13.52 (12.84–14.35) | 13.53 | 13.87 (13.16–14.76) |
  | Kernel density with holidays as Sundays | 11.42 (10.85–12.08) | 11.90 | 12.92 (12.12–13.88) |
  | LightGBM, refitted every 28 days | 9.58 (9.15–10.08) | 10.50 | 11.74 (11.07–12.57) |
  | Chronos-3 Large, meter readings alone | 8.60 (8.24–8.99) | 9.59 (9.14–10.09) | 10.96 (10.37–11.66) |

- **Day 14, for the supplement:** 15.50, 13.80, 12.55 and 11.67 in the same order.

**b. History and model size, days 1 and 7.**
- **Design:** the draft's panel (old Fig. 4c) restricted to days 1 and 7. Each violin, its points
  and median tick show the 77 site differences against Chronos-3 Large with 32,768 half-hours. The
  white diamond and black bar show the equal-site mean and paired 95 % interval. The axis is the
  draft's inverse hyperbolic sine scale, shared with c.
- **Values:**

  | Comparator | Day 1 | Day 7 |
  |---|---|---|
  | Chronos-3 Large, 672 half-hours | +0.84 (0.67–1.09); 77 sites favour the longer history | +1.82 (1.59–2.07); 77 sites |
  | Chronos-3 Large, 8,192 half-hours | +0.32 (0.19–0.49); 74 sites | +0.55 (0.39–0.72); 74 sites |
  | Chronos-3 Base, 32,768 half-hours | +0.05 (0.01–0.09); 55 sites | −0.01 (−0.06–0.05); 44 sites |

- **History check** (`out/fig4b_history_check.csv`, the rule of `foundation.inputs_for`):
  - At every test issue, at all 77 sites, at both days, the history reached the cap. The actual
    lengths are therefore 672, 8,192 and 32,768 half-hours: 2.0, 24.4 and 97.5 weeks.
  - History is gap-filled causally: two slots forward, then a week earlier, then forward.
  - Gap-filled share of the history supplied, mean / 95th percentile / maximum over cases:

    | Cap (half-hours) | Mean | 95th percentile | Maximum |
    |---|---|---|---|
    | 672 | 0.9 % | 6.4 % | 59.7 % |
    | 8,192 | 1.9 % | 11.2 % | 96.4 % |
    | 32,768 | 1.6 % | 7.4 % | 28.5 % |

**c. Between sites, day 1.**
- **Comparison:** LightGBM refitted every 28 days minus Chronos-3 Large. This replaces the draft's
  single LightGBM fit.
- **Marks:**
  - First column: all 77 sites as a violin with median tick, plus the mean and paired 95 % interval.
  - Then one column per service group: points in the group colour and shape, with a median tick.
    The column names on the axis replace a key.
- **Values:** mean +0.98 (0.83–1.14) points; 77 of 77 sites have lower CRPS with Chronos-3 Large.
  Site range is 0.06 to 5.27.
- **Group medians (descriptive, no group intervals):** acute 1.29 (11 sites), other inpatient 0.68
  (26), other clinical 0.66 (40).
- **Paired gap at later days:** +0.91 at day 2 (77 sites), +0.79 at day 7 (73 sites) and +0.88 at
  day 14 (72 sites).

**d. Quantile reliability, day 1.**
- **What is drawn:** for the four forecasts of a, the share of half-hours at or below each of the
  13 archived quantiles minus the level, in percentage points.
  - The share is pooled over the 1,199,016 half-hours, as in the draft's panel and Table 1's
    coverage. The dashed grey line marks zero.
  - Colours are as in a. Chronos-3 Large is heavier. The eight-week mean is dash-dot because its
    grey matches LightGBM's green in greyscale.
  - One key sits under the panel.
- **Range of deviations:**

  | Forecast | Lowest | Highest | Shape |
  |---|---|---|---|
  | Chronos-3 Large | −2.37 | +2.38 | S-shaped: lower quantiles too low, upper too high |
  | Weighted mean over eight weeks | −1.28 | +3.87 | |
  | Kernel density with holidays as Sundays | −1.78 | +1.40 | |
  | LightGBM, refitted every 28 days | −0.61 | +1.47 | |

  Chronos-3 Large's S-shape matches its 84.2 % coverage of the central 80 % interval.
- **Not drawn, but in the data file:**
  - Equal-site shares and their intervals. These differ from the pooled shares by at most 0.08
    points.
  - Block-bootstrap intervals for the pooled deviations. These are wide: up to 6.8 points across
    for the eight-week mean, 4.8 for kernel density, 4.0 for LightGBM and 2.1 for Chronos-3 Large.
- **For the benchmark table** (`out/fig4d_coverage_width.csv`): central 80 % interval at day 1.

  | Forecast | Coverage, pooled | Coverage, equal-site (95 % CI) | Mean width, pooled | Mean width, equal-site |
  |---|---|---|---|---|
  | Weighted mean over eight weeks | 78.8 % | 78.7 % (77.3–80.1) | 45.2 kWh | 59.1 % |
  | Kernel density with holidays as Sundays | 80.6 % | 80.6 % (79.3–81.8) | 37.6 kWh | 51.3 % |
  | LightGBM, refitted every 28 days | 78.7 % | 78.7 % (78.0–79.5) | 20.4 kWh | 39.1 % |
  | Chronos-3 Large | 84.2 % | 84.2 % (83.7–84.7) | 23.1 kWh | 40.4 % |

  Equal-site width is in % of each site's mean.

## Checks (`fig4_scores.py`, all assertions)

**Current evidence in the brief.** All six claims were reproduced:

| Claim | Brief | Recomputed |
|---|---|---|
| Latest reading | 32.73 % | 32.73 % |
| Same weekday and time | 15.15 % | 15.15 % |
| Weighted mean over eight weeks | 13.52 % | 13.52 % |
| LightGBM, refitted every 28 days | 9.58 % | 9.58 % |
| Chronos-3 Large | 8.60 % | 8.60 % |
| Chronos-3 Large lower at every site | 77 of 77 | 77 of 77, paired difference −0.977 (−1.140 to −0.827) |

**Means.** Every model and lead (11 forecasts × 4 leads) was checked against:
- the v2 score table, where filled, to 1e-6;
- the v2 figure summary (all leads), to 1e-6;
- the article's Table 1, to two decimals.

**Draft cache.** The block × site sums equal the draft's own cache (read only) for all 32
model-lead pairs.

**Published pairs.** LightGBM refitted minus Chronos-3 Large at days 1, 2, 7 and 14 matches the
published pair tables in mean, interval, 25 blocks, 3,999 draws and site counts:
- `clinical_forecasting/analysis/pairs.csv`;
- `clinical_review/revision/half_hour_pairs.csv`.

**Coverage.** Pooled coverage and width match the v2 score table.

**Reliability.** 39 shares match the v2 reliability data, which is stored to four decimals.

**Exports:**
- No site code, trust, roster key, location, raw reading or cache appears in `out/` or
  `checks.json`. They were scanned against the 95 roster site and trust values, with no hits.
- `cache/` keeps only the roster array position `j`.

## Departures and what is missing

1. **a.**
   - Diamonds in role colour with a bar in the same colour, not the white mean diamond of b and c.
     Four models share a day, and colour plus the direct label tells them apart.
   - Days 3–6 are absent: no archived forecast. Adding them needs new 16:30 forecasts scored on
     whole target days.
   - Day 14 is left to the supplement.
2. **b.**
   - Days 1 and 7 only, as the brief asks.
   - The text's "2.92 points fourteen days ahead" is a day-14 number, so it is not visible in b.
     At day 7 the figure is 1.82.
3. **c.**
   - Group columns replace the draft's ranked sites with per-site intervals. Per-site intervals are
     not drawn. They can be added in a supplementary panel.
   - The overall mean and its paired interval are the brief's statistic.
4. **d.**
   - It has its own key although a's direct labels name the same models, so the panel reads alone.
   - The dash-dot line for the eight-week mean is new; elsewhere all four lines are solid.
5. **Naming.** Chronos-3 Large with meter readings alone appears as "Chronos-3 Large, 32,768
   half-hours" in b's key, because that panel is about history, and as "meter readings alone" in a
   and d. It is the same forecast.

## For the writer (not changed here)

**Text references to the old panels in `main.tex`:**

| Line | Current wording | Problem |
|---|---|---|
| 215 | "Fig. 4a illustrates a week of forecasts" | The fan is gone; Fig. 1c now holds the example |
| 219 | "at all four forecast horizons … (Fig. 4b)" | The old comparator panel is gone; a shows days 1, 2 and 7 |
| 221 | "(Fig. 4d)", the single LightGBM fit | Now c, with the refitted LightGBM |
| 223 | "(Fig. 4c)" | Now b |
| 307 | "On the Thursday in Fig. 4a" | Refers to the old fan |
| 386 | "(Fig. 4e)" | Now d |

**For the caption:**
- Define CRPS once and say that lower is better.
- State that intervals in a–c are 95 % confidence intervals for an equal-site mean, while d and the
  table concern 80 % predictive intervals.
- Explain the direction of the differences in b and c.
- Say that d is pooled over half-hours.
- Mention the inverse hyperbolic sine axis.
- Say that days 3–6 were not scored.

**Interpretation limits:**
- d's block-bootstrap intervals (pooled share, not drawn) exclude zero at only some levels:

  | Forecast | Levels excluding zero (of 13) | Pattern |
  |---|---|---|
  | Chronos-3 Large | 10 | S-shape: −2.4 at 5 %, +2.4 at 80 %; intervals too wide, as its 84.2 % coverage says |
  | Weighted mean over eight weeks | 4 | |
  | Kernel density with holidays as Sundays | 3 | |
  | LightGBM, refitted every 28 days | 0 | |

  The other deviations are within block-to-block variation.
- The benchmark cannot tell whether a site's series was in Chronos pretraining.

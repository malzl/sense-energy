# Figure 4 · daily-issue layout proof (panels only)

Brief: `../README.md`, "Figure 4", 22 December 2026. These are panels only; the combined
in-context proof is built separately. Production note, kept out of the artwork: **Daily issue at
16:30 · layout proof**.

## Run

    .venv/bin/python …/current/fig4/fig4a_crps.py --cadence 24h   # likewise b, c, d

Every script reads only `current/data/<cadence>/`. On every row it asserts `period=test`,
`test_start=2025-04-01`, `test_end=2026-05-08` and `refresh_hours` (24 for `24h`, 6 for `6h`).
For the six-hourly switch, rerun all four with `--cadence 6h`. Every file is also checked for the shared first issue (31 Mar 2025 16:30), and the `week` rows and reliability rows for the brief's error counts: 9,584,082 per method (daily) and 38,237,341 (six-hourly; 1,596 issues). The 24h check numbers below are
asserted only for `24h`. Recheck ranges, because each script asserts that its data fit its axis
limits. Shared code is in `../_current_fig45.py`; it is not `_fig45.py`, a name already used in
`focused/figure_code`.

## Definitions common to all panels

- **Issue and lead days.** One issue a day at 16:30 local time, with readings to 16:30 assumed
  available. First issue 31 Mar 2025 16:30, last 7 May 2026 16:30. The brief gives 399 issues;
  the tables do not carry an issue count.
- Lead day k is the 24-hour window of leads 24(k−1)+0.5 to 24k h: day 1 = 0.5–24 h, day 7 =
  144.5–168 h. The separately reported next-calendar-day scores are not used.
- **Errors per method:** 9,584,082 over the week; by day, from day 1 to day 7: 1,398,521,
  1,391,478, 1,380,367, 1,369,399, 1,358,602, 1,348,026 and 1,337,689. 103 quantile levels.
- **Methods**, meter history only. The four methods are shown in this order, with the same style
  in every panel:

  | Data key | Label | Colour | Stroke | Mark |
  |---|---|---|---|---|
  | `cpu_lastweek` | Previous week | grey | dotted | open pentagon |
  | `cpu_ewma` | Eight-week weighted mean | dark grey | dash-dot | filled pentagon |
  | `cpu_uni` | LightGBM | green | dashed | open diamond |
  | `large` | Chronos-3 Large | blue | solid | filled diamond |

  Circles, squares and triangles stay with the site groups.
- **Units:** % of each site's mean grid demand during estimation (1 Jun 2023–30 Jan 2025). Each
  score is averaged within site first, then over 77 sites with equal weight. Lower is better for
  CRPS, MAE and width; coverage should be near 80%.

## Panels

| Panel | Size (mm) | Source and quantity | Notes |
|---|---|---|---|
| a | 168 × 58 | `fig4abc_scores.csv`, `day_1`–`day_7`: `crps_pct`, `lo95`, `hi95` | Seven points per method joined by fine lines; slender pointwise 95% confidence intervals from 3,999 draws of common 14-day block weights, taken from the table. Methods are staggered by ±0.04 and ±0.12 day. Direct labels at the right serve as the figure's only key. |
| b | 54 × 52 | Same rows, `mae_pct` (median forecast) | No intervals. The two weekly references stay apart by stroke and mark. |
| c | 54 × 52 | Same table, `week` rows (all 336 half-hours): x `width80_pct`, y `coverage80_pct` | Dashed reference at 80%; no fitted line. |
| d | 54 × 52 | `fig4d_reliability.csv`, 103 levels per method: x `quantile_pct`, y `deviation_pp` | Pooled over all eligible observations and leads, not site-weighted like c. Positive means more observations fell at or below the quantile than its stated probability. Tails kept; fine solid zero line; y range −12.5 to 3. |

The axes of b, c and d share their position (left 12.5 mm, bottom 10 mm, 39 × 39.5 mm), so the
three read as one row.

## Checks (24h, asserted in code)

| Method | Day 1 CRPS | Day 7 CRPS | Weekly 80% coverage | Weekly width |
|---|---:|---:|---:|---:|
| Previous week | 15.66 | 15.70 | 76.59 | 55.35 |
| Eight-week weighted mean | 14.71 | 14.68 | 72.49 | 48.85 |
| LightGBM | 11.66 | 13.66 | 75.47 | 45.49 |
| Chronos-3 Large | 8.01 (7.75–8.28) | 10.98 (10.48–11.64) | 82.68 | 45.29 |

All match the brief to two decimals.
- 9,584,082 errors per method in the `week` rows and in every reliability row.
- The lowest reliability value is the eight-week weighted mean at −11.33 pp, near 60%. The axis
  reaches −12.5, beyond the required −11.4.
- Direct labels at day 7 sit at least 2.6 mm apart.
- Every panel was checked at print size and in greyscale. Methods stay distinct by mark shape,
  fill and stroke.

## Departures and remarks

- Reference marks are pentagons, not triangles: a downward triangle on an interval line reads as
  an arrow, and triangles belong to other clinical sites.
- The y-axis label of d reads "Observed minus stated (percentage points)" on two lines, to fit
  54 mm.
- **For the writer:**
  - Chronos-3 Large over-covers: 82.7% for the week, rising from 80.3% on day 1 to 84.5% on
    day 7. Its reliability curve lies below zero to about the 35% level and above it from there
    to 99.9%.
  - LightGBM and Chronos-3 have nearly equal weekly widths (45.5 and 45.3) but coverage of 75.5%
    and 82.7%.
  - CRPS confidence limits apply to a only.

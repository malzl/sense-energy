# Figure 6, first proof: technical notes

Brief: `../forecasting.md`, section 3, "What do calendar, weather and activity data add?" and the
shared rules in `../README.md` (21 December 2026). This is a working copy. `profiles/revision` (the
article, its figure numbers and captions), the `focused/figure_code` originals and the other proofs
are unchanged. Captions are left to the writer.

## Files and build

| File | Role |
|---|---|
| `fig6_data.py` | Recomputes every score from the frozen arrays and writes the anonymous `data/` files. Run it first (several minutes, CPU). |
| `_fig6.py` | Shared style: the draft's `_nature` and `_framework`, imported read-only. |
| `fig6a_holidays.py`, `fig6b_weekend.py`, `fig6c_weather.py` | One script per panel. `out/` holds each as vector PDF, 600 dpi PNG and plotted-data CSV. |
| `build_proof.py` | Renders the panels and sets them in a temporary copy of the article. Writes `proof/main.pdf`, `proof/figure6_page.pdf` with colour and greyscale PNGs, and `proof/page_current_vs_proof.pdf` (A3, current page beside the proof). |

How the proof is set:

- Only the two panel rows of the `fig:covariates` float are replaced: row 1 is a at full width, row 2 is b | c.
- The caption becomes a placeholder of the current caption's height. Both heights are measured in the article's own preamble (+134.6 pt).
- The old panels c and d (imports on cold and hot days; temperature CRPS) are left out because they move to Fig. 7.
- In the working copy the figure keeps its current number, Fig. 5. It becomes Fig. 6 in the proposed sequence.

Checks on every build:

- No overfull box or missing panel.
- The figure stays on page 10.
- The article stays at 22 pages, the same as the unchanged article compiled the same way.

Sizes at print:

- a: 168 × 52 mm.
- b and c: 81 × 60 mm each.
- Liberation Sans at 7 pt (axis labels) and 6.5 pt (ticks, keys, row and facet names).

Every proof page was checked at print size and in greyscale:

- a: open and filled marks.
- b: service groups by shape.
- c: rows named directly.

## Conventions

- **Gain:** reference CRPS minus new CRPS, in percentage points of the site's estimation-period mean half-hourly grid demand. Positive favours the added input.
- **Sign checks:** the archive stores most contrasts as new minus reference (`change`). Every sign was flipped and checked against both underlying scores.
- **Scores:** every score is recomputed with the archive's `crps13`, which uses the 13 archived levels with a linear quantile function and constant tails. The same 13 levels are used for both arms of each pair.
- **LightGBM levels:** LightGBM's 7 fitted quantiles were interpolated linearly to the 13 levels in `trees.py`.
- **Averaging:** half-hours are averaged within a site, then sites are weighted equally.
- **Axis wording:** "grid demand", as the shared brief asks. The draft's `N.LABELS` still say "import", so the three axis strings are kept in `_fig6.py`.

## a · Bank holiday calendar

**Source**

- `hospital_forecast_v2/forecasts/events_d01/large_c32768_{none,flag}.npy`: Chronos-3 Large, up to 32,768 half-hours of meter history, one day ahead, with and without the holiday calendar.
- Scored with `calendar_scores.events`.
- The result reproduces `calendar/fig3a_holiday_dates_data.csv` (rtol 1e-8) and `calendar_contrasts.csv`.

**Grouping and units**

- Each holiday's CRPS is the equal-site mean over the sites scored that day (65–77 sites).
- Lines join the two arms on each date.
- The 22 earlier dates are drawn smaller and unlabelled, set apart from the 7 test dates. Each group has a facet name.
- Year rows sit under the dates. The test dates are named.

**Gain strip, mean gain with 95% intervals**

| Sample | Dates | Site-days | History only | Calendar | Gain [95% interval] | Improved |
|---|---:|---:|---:|---:|---:|---:|
| Earlier holidays, Jan 2023–May 2025 | 22 | 1,625 | 16.26 | 8.39 | 7.87 [5.26, 10.10] | 21 of 22 dates |
| Test holidays, Aug 2025–May 2026 | 7 | 516 | 12.67 | 7.71 | 4.96 [2.52, 8.33] | 7 of 7 dates |
| Ordinary test days | 333 | 24,690 | 8.520 | 8.509 | 0.011 [−0.005, 0.032] | 37 of 77 sites |

- Holiday intervals resample holiday periods (Christmas to New Year and Easter kept together), with 3,999 draws and seed 413, as in the calendar study. This gives 15 earlier periods but only 4 test periods, so the test interval is coarse.
- The ordinary-day interval resamples common 14-day calendar blocks across sites, with 3,999 draws.

**Check of the brief's 39%**

- The mean relative reduction on the 7 test holidays is 39.1%, computed as 1 − mean calendar / mean history.
- Its period-resampled 95% range is 23.8 to 53.9%.
- The mean of the per-date relative reductions is 36.5%.

**Caveat for the writer**

- The archive labels the 7 test-period holidays `dev` and the 22 earlier ones `confirm`.
- The calendar README says: "The seven later dates informed the comparison. Treat the 22 earlier dates as a retrospective assessment."
- So the seven dates lie in the test period, but they were seen when the holiday comparison was designed.

## b · Weekly routine and the holiday gain

**Source**

- Same holiday cases as a.
- Predictor `advance.contrast`: 1 − mean weekend / mean weekday demand over 08:00–18:00 in the 12 weeks before each issue.
  - Holidays are excluded.
  - It needs at least 40 weekend and 100 weekday readings.
- One holiday case lacks the predictor, leaving 2,140 site-days.
- The site means reproduce `calendar/fig3d_working_week_data.csv`, and the line reproduces `calendar_regression.csv`.

**Grouping and units**

- One mark per site, with x and y as the site's means over its holidays.
- Marks use the three service groups of `_nature`, with colour plus shape.
- The y axis is the gain. The sign is flipped from the original panel's "change".
- Two facets share the axes:
  - left, "All 29 holidays": the descriptive estimate;
  - right, "7 test holidays": the test dates only.
- Lines are case-weighted least squares over site-days. Each is drawn across the range of that facet's site means.

**Repeated site observations**

Each site contributes several holidays: 21–29 on the left, 1–7 on the right. The slope intervals therefore come two ways:

- holiday periods resampled (the study's method);
- sites resampled with all their holidays (a cluster bootstrap over the 77 sites).

| Sample | Site-days | Slope per 10 points | Periods resampled | Sites resampled | Slope through site means | Spearman, site means |
|---|---:|---:|---:|---:|---:|---:|
| All 29 holidays | 2,140 | 3.21 | [2.41, 4.01] | [2.43, 4.03] | 3.43 | 0.874 |
| 7 test holidays | 515 | 2.00 | [0.96, 3.27] (4 periods) | [1.36, 2.69] | 2.06 | 0.758 |

The descriptive 29-holiday estimate (3.21 [2.41, 4.01]) is the number in the article. On the seven test dates alone the slope is smaller but positive.

## c · Issued against typical temperature

**Source**

- Day-one arrays `forecasts/d01/*` (test year) and `forecasts/confirm_d01/*` (earlier year), scored with `score.Panel`.
- Typical arm: `*_tempclim`, the site's mean of the same issued series at the same half-hour and day of the year. It pools a centred 31-day window and leaves the target year out (`weather.py`).
- Issued arm: `*_temp`, the ECMWF ensemble control initialised at 00 UTC on the issue date, from the TIGGE archive.
- Within each pair:
  - both arms keep the holiday calendar and meter history;
  - the model, date set and weather product are the same.

**LightGBM fitting**

- Per `trees_d01.json`, both temperature variants used the same 51,039 training and 4,313 validation cases.
- They used the same parameters and the same budget: at most 3,000 trees, early stopping after 100.
- The refitted variants used the same 13 refit blocks with identical training cases.

**Rows, mean gain with 95% interval**

| Row | Dates | Typical | Issued | Gain [95% interval] | Sites improved |
|---|---:|---:|---:|---:|---:|
| Chronos-3 Large, 1 Jun 2025–8 May 2026 | 340 | 8.449 | 7.949 | 0.50 [0.41, 0.60] | 75 of 77 |
| Chronos-3 Large, 1 Jun 2024–31 May 2025 | 363 | 8.730 | 8.248 | 0.48 [0.41, 0.55] | 74 of 77 |
| LightGBM refitted every 28 days, test year | 340 | 9.616 | 9.408 | 0.21 [0.13, 0.29] | 65 of 77 |
| LightGBM fitted once, test year | 340 | 9.785 | 9.610 | 0.17 [0.11, 0.25] | 62 of 77 |

- Intervals resample common 14-day calendar blocks across sites (25 blocks, or 27 in 2024/25), with 3,999 draws and seed 413 (`score.Panel.paired`).
- The weather notes instead used random exponential block weights and gave [0.42, 0.60] for the first row.
- Each row shows one point per site, a light density, the median (short line), and the mean (diamond) with its 95% interval.

**Leads**

- Only day 1 has archived temperature arms.
- Day 2 was dropped for GPU time, a protocol deviation recorded in `weather.py`; its inputs exist.
- So no other lead is drawn and no line joins leads.

**Solar row**

- Left out: there is no verified matched comparison of irradiance beyond temperature in the archive.

## The brief's numbers

All are recomputed on the same 340 dates, 77 sites and 1,199,016 half-hours at 13 levels.

- **8.60, 8.49, 8.45, 7.95:** reproduced as 8.6032, 8.4936, 8.4487 and 7.9490.
- **Gains along that sequence:**

  | Step | Gain [95% interval] | Sites improved |
  |---|---:|---:|
  | History → calendar | 0.110 [0.027, 0.208] | 60 of 77 |
  | Calendar → typical | 0.045 [0.037, 0.052] | 75 of 77 |
  | Typical → issued | 0.500 [0.408, 0.601] | 75 of 77 (the brief's "75 of 77": reproduced) |
  | Calendar → issued | 0.545 [0.457, 0.639] | 77 of 77 (the brief's "all 77": reproduced) |

- **7.6% relative reduction from 8.60 to 7.95:** 7.60%, reproduced.
- **Chronos-3 Large with issued temperature against refitted LightGBM with issued temperature:** gain 1.46 [1.32, 1.62] at 13 levels. The revision README gives 1.48 [1.34, 1.64] for the 103-level forecast.
- **7.93 at 103 levels:** taken from `clinical_review/revision/README.md` and not recomputed. The typical-temperature arm has no 103-level archive, so the input comparison stays at 13 levels.

## d · Earlier visits (not drawn)

- Only the aggregate is verified: `papers/clinical_forecasting/analysis/visits_crps.csv`.
- For the text: visits from two and seven days earlier gave a mean gain of −0.11 points (95% interval −0.21 to −0.04) in November–December 2024. Four trusts improved.
- Draw the panel, labelled "Earlier visits, 2024", only after `visit_transfer.py`'s seven-quantile refit supplies anonymous trust contrasts with matching totals.

## Departures from the original panels

1. **a at full width.** It adds a gain strip with intervals over events and the ordinary-day reference.
   - Both arms are drawn in Chronos blue: history only open, calendar filled. The original used grey and blue. The colour keeps the model's meaning across the figure and the fill gives the greyscale cue.
   - The earlier dates are smaller and unnamed.
2. **b in two facets.** It uses three service groups (the original had two), shows gain instead of change, and draws a line per facet.
3. **c is new.** The original temperature CRPS panel moves to Fig. 7 with the cold and hot spells.
4. **Wording.** Axis labels say "grid demand" instead of "import".

## Still missing

- **Day 2 to 7:** temperature arms. The control archive supports two complete target days; seven need steps to +192 h.
- **Fixed-past check:** typical versus issued changes past and future temperatures together. A check that holds past temperatures fixed needs new forecasts.
- **Solar:** a matched downward-solar comparison on the same weather source with the same temperature features, on 320 IFS dates (319 joint). After that, separate control, ensemble-mean and spread experiments, recording cycle, publication assumption, site matching, interpolation and accumulation conversion.
- **Visits:** trust-level contrasts (see d).
- **103-level comparison:** typical temperature at 103 levels, if a full-distribution input comparison is wanted.

## For the writer

- Article text that cites the old Fig. 5c,d (imports on cold and hot days; spells) needs new targets once those panels move to Fig. 7.
- The 39%, 21 of 22, 7 of 7 and 3.21 [2.41, 4.01] still hold.
- The seven-date slope (2.00 per 10 points, sites resampled [1.36, 2.69]) is new.
- Mention the `dev`/`confirm` labelling of the holiday dates (see a).
- Say that c is day 1 only and that the intervals resample 14-day blocks.
- "Lower is better" applies to CRPS; "positive is better" applies to gain.

**Credits:** temperatures are from the TIGGE archive (ECMWF). No visit data are drawn.

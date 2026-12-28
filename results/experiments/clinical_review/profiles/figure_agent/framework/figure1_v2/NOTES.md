# Figure 1, second proof: record for review

Brief: `../README.md`, "Figure 1 · How we study electricity demand from the grid" (21 December 2026).
Working copies only. `profiles/revision` (article, figure numbers, captions) and the first proof in
`../figure1/` are unchanged.

## Files

| | |
|---|---|
| `example_week.py` | reads the private cache once; writes anonymous `data/example_week.csv` and `data/verification_halfhour.csv` |
| `_layout.py` | shared sizes, inventory copy, row positions of a and b, bank holidays (asserted 22 + 7) |
| `fig1a_data.py` … `fig1d_methods.py` | one script per panel; `out/` holds a print-size PDF, PNG and plotted data for each |
| `build_proof.py` | renders the panels and sets them in two copies of the article |
| `proof/with_e/` | `main.pdf`, `page3.pdf`, `page3.png`: rows a+b, c and d, plus a LaTeX frame reserving e (working proof only) |
| `proof/a_to_d/` | the same without e |
| `proof/page3_current_vs_proofs.pdf` | A3: current page 3 beside each variant |

Build: `.venv/bin/python …/figure1_v2/build_proof.py`. Checks on each run: no overfull box,
Figure 1 on page 3, 22 pages as in the current article. The caption is a placeholder of the
current caption's height (41 mm). The writer drafts the caption.

Sizes at print: a and b 81 × 52 mm each; c 168 × 47 mm; d 168 × 46 mm; e reserved at 168 × 22 mm.
Liberation Sans at 7 pt and 6.5 pt; colours and shapes from the draft's `_nature`.

## Dates, samples, quantiles and assumptions

**a.** 84 meters at 77 clinical sites in 18 NHS trusts across six English regions; 11 acute,
26 other inpatient, 40 other clinical (`profiles/cohort.json`, asserted). The five inventory rows
use the brief's proposed copy. The optional secondary line (hospital activity, air quality) is left
out for space.

**b.** Proportional date axis, 1 Dec 2022 to 1 Jun 2026.
- Period band: initial history 7 Dec 2022–31 May 2023 (outlined); estimation 1 Jun 2023–30 Mar 2025;
  validation 1 Apr–30 May 2025; test 1 Jun 2025–8 May 2026 (`support.csv`, asserted). The one-day
  gaps after 30 Mar and 30 May are kept.
- Rows, aligned with a:
  1. meter readings 7 Dec 2022–8 May 2026;
  2. estates returns as three adjacent financial years, Apr 2023–Mar 2026 (the release dates
     19 Dec 2024, 16 Oct 2025 and 15 Oct 2026 are not drawn);
  3. calendar, with 22 earlier and 7 test weekday bank holidays;
  4. weather: a TIGGE bar 1 Dec 2022–31 May 2026, all fields, 1278 complete 00 UTC runs; beneath
     it, a thin bar for IFS open-data downward solar from 6 Mar 2024, every 00 UTC run date present
     to 31 May 2026, so there are no gaps to draw (21 runs incomplete for some site, member or step);
  5. visitation, 1 Jan–31 Dec 2024, labelled "2024 footfall".

**c.** One forecast, as the brief specifies.
- Case: the anonymous inpatient site of the original Fig. 1 example. Chronos-3 Large with that
  site's meter history alone, issued 16:30 local time on Monday 6 October 2025, covering the 336
  half-hours of Tuesday 7 to Monday 13 October. The forecast has 103 native quantile levels from
  0.1 % to 99.9 %.
- Drawn: the 10th to 90th and 25th to 75th percentiles as bands, the median dashed, observed
  readings in black.
- Readings shown: 129 half-hours of history from 00:00 Saturday 4 October, all complete. The
  15 half-hours from 16:30 to midnight on Monday are observed but have no forecast; they lie in
  the grey region of readings revealed after the issue.
- Top axis: hours after issue, with ticks at 0, 24, …, 168 on the 16:30 instants. The midnight end
  of the window (+175.5 h) is not labelled.
- Scores, computed from all 103 levels but not drawn: mean CRPS 0.128 kWh per half-hour; 301 of 336
  observations inside the central 80 % interval. Inside counts per day, Tuesday to Monday: 45, 44,
  46, 43, 41, 45 and 37 of 48. These are a data check for one site and week, not a calibration claim.
- This seven-day trace is separate from the benchmark leads of 1, 2, 7 and 14 days; the caption
  should say so.

**d.** Three blocks, left to right.
- **Models.** Families in the draft's role colours, headed "Estimated from hospital records"
  (reference forecasts; seasonal ARIMA and LEAR; kernel density and ridge regression; LightGBM
  pooled across sites) and "Pretrained on other data" (Chronos-2; Chronos-3 Base and Large).
  Ridge regression appears only in the comparisons that use other sites; the caption should
  say so.
- **Information.** One row per source, each drawn as a small mark of that data.
  - Rows 1–4, the main day-ahead comparison, share one stripe.
    1. Meter history: the observed readings of c.
    2. Bank holidays: the 7 test-period dates on a line spanning the test period.
    3. Typical temperature: an illustrative 31-day centred mean of row 4. The analysis itself uses
       the same half-hour and calendar window in other years; the mark shows only that this input
       is smooth.
    4. Temperature forecast: the day-ahead daily mean 2-m temperature from the ECMWF control
       forecast, median across sites, 1 Jun 2025–8 May 2026
       (`focused/figure_code/out/weather_year_data.csv`).

    Rows 3 and 4 are alternatives, each added to history and calendar; the caption should say so.
  - Row 5, earlier visits, has its own stripe: median daily footfall at 15 sites,
    20 May–2 June 2024 (`profiles/activity_fortnight.csv`).
  - Row 6, other sites, has its own stripe: a schematic with a target site and five neighbours. It
    shows no positions, weights or values.
- **Verification.**
  - The distribution function for Tuesday 7 October 10:30 from c is drawn through all 103 levels by
    linear interpolation. It is set to 0 below the 0.1 % quantile and 1 above the 99.9 % quantile.
  - The observation is drawn as a step at 2.6 kWh. The tint marks the gap between the two curves;
    CRPS integrates the square of that gap. CRPS for this half-hour: 0.186 kWh.
  - Beneath, on the same kWh axis, two interval rows (both values from all 103 levels):

    | Half-hour | 80 % interval | Median | Observed | Result | CRPS |
    |---|---|---|---|---|---|
    | Tue 10:30 | 1.84–3.22 | 2.29 | 2.6 | inside | 0.186 |
    | Mon 12:00 | 1.71–3.07 | 2.17 | 4.1 | outside | 1.503 |

    The rows show coverage and width.
  - "Lower is better" for CRPS belongs in the caption.

**Exports.** The CSVs in `out/` and `data/` hold no site, trust, roster key, location, raw panel or
cache content. They do hold the observed readings and the five drawn percentiles of one anonymous
site for ten days in October 2025, as plotted.

## Departures from the brief

1. **b, period band.** It sits in the space beside a's site symbols instead of on the meter row.
   The meter row then shows the coverage of readings, like the other sources, and the top of b is
   no longer empty.
2. **b, row labels.** There are none: rows read across from a. The caption names the two weather
   bars (TIGGE, all fields; IFS downward solar).
3. **c, day labels.** The month appears on the first day only ("Sat 4 Oct", "Sun 5", …), so the
   labels do not run together at print size.
4. **c, lead axis.** It adds 0 at the issue rule. This replaces a text label for the issue.
5. **d, information marks.** These show the kind of data, not the inputs of the case in c. The only
   exception is meter history, which is c's own data. The "typical temperature" curve is an
   illustration (see above).
6. **e.** Drawn only as a LaTeX frame in the working proof. No artwork and no curves.

## For the writer (not changed here)

- `main.tex` lines 161 and 428 cite Fig. 1 as a whole and still fit.
- Line 215 ("At 16:30 on Wednesday … the previous Thursday … (Fig. 1c)") and line 257 (the Fig. 3a
  caption, "The week that includes the Thursday forecast in Fig. 1c") describe the old panel c.
  The new c is a seven-day forecast issued on Monday, so these sentences need new wording or a new
  target.
- The caption should explain:
  - the rows of b and the two weather bars;
  - the grey region after the issue;
  - the alternatives in d;
  - ridge regression with other sites;
  - "lower is better";
  - that c is not one of the benchmark leads.

## Proposals for e (not drawn)

1. **Weather scenario at one site.** Keep the same site, issue and history, and change only the
   temperature and irradiance inputs: baseline forecast against a hotter, sunnier path, e.g. an
   ensemble member or the July 2025 heat. Show the median and 80 % band of both, and the
   half-hours where they separate. This needs a scenario path that can be defended and a model that
   takes weather as an input; Chronos-3 with history alone does not.
2. **Afternoon difference by floor area.** Compare afternoon demand on matched warm and cool days
   across floor-area groups, only if the matched contrast holds up. This is closer to a result than
   to a method, so it may belong in a later figure.

The `a_to_d` proof is the clean alternative if e is dropped.

## Credits

- The visits mark in d and the visitation row of a and b use Oxford Partnership data. The full
  acknowledgement is in `_layout.CREDIT` and the d data file.
- The temperature mark in d uses ECMWF forecasts from the TIGGE archive.
- Row 4 of b shows only the dates of the IFS open-data archive. If values from it are shown later,
  credit "Contains ECMWF open data", CC BY 4.0.

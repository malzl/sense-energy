# Figure 5 · daily-issue layout proof (panels only)

Brief: `../README.md`, "Figure 5", 22 December 2026. These are panels only; the combined
in-context proof is built separately. Production note, kept out of the artwork: **Daily issue at
16:30 · layout proof**.

## Run

    .venv/bin/python …/current/fig5/fig5a_kw.py --cadence 24h   # likewise fig5b_pct, fig5c_weekday, fig5d_lowest

Inputs:
- `current/data/<cadence>/`: `fig5c_calendar.csv`, `fig5d_lowest.csv`, and `fig4abc_scores.csv`
  for the reference line in c and the cross-check in a/b;
- `profiles/rolling/private/figure_brief/<cadence>/fig5ab_buildings.csv` (local only).

Every row of every file is checked for `period=test`, `test_start=2025-04-01`,
`test_end=2026-05-08` and `refresh_hours` matching the cadence. Check numbers are asserted only
for `24h`. For the six-hourly switch, rerun all four with `--cadence 6h`, together with Figure 4.

Figure 2d's marks are reused by import (`figure2/fig2d_area.py`: `mark`, `handle`, its legend
names), without writing bytecode there. A dark ring around a filled service symbol means reported
CHP units; a plain filled symbol means reported zero; an open symbol means unknown. Service
groups: orange circle (acute), ochre square (other inpatient), black triangle (other clinical).

## Common definitions (a–c)

- **Forecast:** the history-only Chronos-3 Large forecast of Fig. 4, over the first 24 elapsed
  hours (leads 0.5–24 h) after each daily 16:30 issue.
- **Period:** first issue 31 Mar 2025, last 7 May 2026; the brief gives 399 issues.
- **Scores:** CRPS from 103 levels, averaged within site.
  - % of the site's mean grid demand during estimation (1 Jun 2023–30 Jan 2025), or
  - kW of half-hourly mean power (a only).
- **Lower is better.**

## Panels

| Panel | Size (mm) | Quantity | Sample and notes |
|---|---|---|---|
| a | 81 × 56 | Site mean CRPS in kW (`crps_kw`) against 2023/24 gross internal area (m², log) | 62 measured sites in the main axes; the other 15 (all other clinical, CHP unknown) in a detached "Not reported" strip. Log y, 0.02–200 kW. Key for the service groups. |
| b | 81 × 56 | Site mean CRPS in % of mean demand (`crps_pct`), same x | The same 77 sites, identical x positions and strip offsets: three columns at −0.45, 0 and +0.45, assigned in order of normalised CRPS and used in both panels. Log y, 1.2–30%. Key for the CHP states. No trend line in either. |
| c | 168 × 47 | Class mean `crps_pct` by target weekday, with the interquartile range across sites (`site_q25`–`site_q75`) as bars | Three facets: acute 11, other inpatient 26, other clinical 40 sites. Monday–Sunday exclude bank holidays; a detached point pools the 11 shared weekday bank holidays of the test. Dashed reference at the 77-site day-1 mean of Fig. 4a, 8.01%. `lo95`/`hi95` (uncertainty of the mean) and the `all` rows stay in the data file, kept apart from the spread across sites. Dates per weekday: 51–58. |
| d | 168 × 30 | Sites (of 77) at which each method has the lowest test-period CRPS, by lead day | One horizontal stack per day, ten meter-only candidates. Only methods with a non-zero count are drawn and keyed: Chronos-3 Large, Chronos-3 Base, Chronos-2. Ties are counted under `tie`; the daily issue has none, and any would be drawn hatched. |

## Checks (24h, asserted in code)

**Sites (a, b).**
- 77 sites: 11 acute, 26 other inpatient, 40 other clinical.
- 62 have floor area: 11 with CHP units, 46 reporting zero, 5 unknown.
- The mean of the site CRPS values equals the Fig. 4a day-1 mean of 8.0086%.
- Spearman rank correlation with area over the 62 measured sites: +0.885 for kW, −0.217 for %.

**Weekdays (c), all sites:**

| Target day | Mean CRPS (%) |
|---|---:|
| Tuesday | 9.06 |
| Sunday | 5.28 |
| Bank holidays (11 dates) | 11.88 |

**Lowest-score counts (d).**
- Each day's stack sums to 77.
- Chronos-3 Large is lowest at 60 sites on day 1 and 41 on day 7.
- The median gap between the lowest and second-lowest score is small:

  | Day | Median gap (pp) |
  |---|---:|
  | 1 | 0.037 |
  | 2 | 0.037 |
  | 3 | 0.052 |
  | 4 | 0.052 |
  | 5 | 0.053 |
  | 6 | 0.070 |
  | 7 | 0.076 |

**Visual.** Every panel was checked at print size and in greyscale: groups by shape, CHP state by
ring and fill, and the three methods in d by shade.

## Exports

- `out/*_data.csv` holds aggregates only. For a and b that means site counts by group, CHP state
  and area reporting, plus the rank correlation; no site values, not even medians, because some
  cells have one to three sites.
- Per-site plot values are in `private/` and stay on this machine. They have no identifiers;
  floor area is rounded to three significant figures.

## Departures and remarks

- **c:** the interquartile bars are drawn in a tint of the group colour, grey for black, so the
  means stand out. Weekday means are joined by a fine line; the holiday point is not.
- **d:** it fits at 30 mm with a compact key at the right, so it does not need a supplementary
  proof. It describes the observed test only, not a preferred model, so it is optional for the
  main figure.
- **For the writer:**
  - Large absolute errors (a) and poor relative accuracy (b) rank sites differently: +0.885
    against −0.217.
  - Bank holidays are the hardest days for all three groups: 12.2, 10.2 and 12.9%.
  - Sundays are the easiest, except for acute hospitals, where Saturday and Sunday are level at
    6.3%.
  - The lowest-score margin is a few hundredths of a percentage point.

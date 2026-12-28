# Figures 1–5 · Daily issue at 16:30 · layout proof

**Newer version of Fig. 1d:** `temperature/` (one temperature row, no typical temperature; see
`temperature/CHECKS.md`). The pages below still show the earlier one.

Build: `.venv/bin/python …/current/build_proof.py --cadence 24h`. When `data/6h/` exists, rerun
with `--cadence 6h`; Figures 4 and 5 switch in one pass, and Figure 1c-d stays a single issue.

The build starts from a copy of `integrated/`. It does not write to `integrated/`,
`profiles/revision/`, or the earlier proof folders.

## Output (`proof/`)

- **Article in context:** `daily_issue_1630_layout_proof.pdf`, 22 pages (the integrated article
  has 21; the new Fig. 5 adds one).
- **Figure pages:** `figure1_page` to `figure5_page` in PDF and PNG, each with a greyscale twin
  (`_grey`).
- **Machine check:** `build_check.json`.

| Figure | Page | Artwork |
|---|---|---|
| 1 | 3 | `fig1/`: a–c updated, new full-width d (inputs) and e (methods); page without page style |
| 2 | 5 | `fig2/`: new layout (a profiles; b–d by type, area, capacity; key; e reserved) |
| 3 | 6 | a integrated; b and c from `fig3/` (blue bands; shading legend) |
| 4 | 8 | `fig4/`, replaces the benchmark artwork |
| 5 | 9 | `fig5/`, new float after Fig. 4 |

- No overfull boxes, undefined references, BibTeX warnings or LaTeX warnings.
- **Captions:** suggestions for all five figures in `captions/fig<N>.tex`, set in full in the proof
  (Nicolas, 22 December: captions come with the figures). The build stops if a figure and its
  caption exceed the page. Captions 2–5 start from the wording in `profiles/revision`, checked
  against the plotted data; Fig. 2 has no text for the empty panel e yet.
- **Data credits** are part of the captions, checked by the build: Fig. 1 carries the ONS/OS map
  credit (moved with the map from Fig. 2), "Contains ECMWF open data (CC BY 4.0)" (d) and the
  Oxford Partnership line (visits); Fig. 3 keeps TIGGE/Natural Earth, ECMWF and Oxford Partnership.
  Each sentence is asserted to occur in the integrated text.
  The full Oxford acknowledgement stays in the data-availability section.
- **Fig. 1 page:** 0.5 mm free below the caption (`build_check.json`, `fig1_spare_mm`), less than
  one more caption line. The Fig. 1 page has no header or footer (`floatpag`);
  the float reaches 10 mm into the top and 14 mm into the bottom margin.
- **Fig. 2 e reservation: 50.5 mm**, fitted by the build to what its page leaves
  (`fig2e_reserved_mm`).
- Display numbers changed in the proof copy only: Fig. 5 is new, covariates move to 6, trusts to 7.

## Issue times and leads (Figs 4 and 5)

- **Issue:** daily at 16:30 local time.
  - 399 issues, 31 Mar 2025 to 7 May 2026.
  - Targets 1 Apr 2025 to 8 May 2026.
  - 9,584,082 eligible errors per method over all seven lead days.
- **Lead days:** day 1 is leads 0.5–24 h; day 7 is 144.5–168 h. Next-calendar-day scores are not used.
- **Six-hourly comparison:** 1,596 issues and 38,237,341 errors per method. The three refresh
  schedules share issues, so their sample sizes are never added.
- **Scores:** CRPS, MAE and width are percentages of each site's estimation-period mean. They are
  averaged within site, then sites are weighted equally.

## Figure 1

Updated after Nicolas's notes of 22 December: a is a map; the inputs moved to b as labelled
lines; c shows a week with a weekend and a bank holiday Monday; the old d (model list,
inputs and the CRPS verification) is replaced by full-width d (inputs) and e (methods).

**Colour and shading (Nicolas, 22 December).** Quantile bands are blue unless colour shows the site
type: c, d and e use one blue, with the same tones for the central 50 % and 80 %. Weekends and bank
holidays have one pair of greys, with a legend in each of c, d and e. In greyscale the 80 % and
weekend swatches look nearly alike; position tells them apart in the plots.

**a**
- Heading: 84 meters, 77 sites, 18 trusts, six regions (asserted).
- England map with the seven NHS regions (ONS boundaries).
- One mark per site, by service group, at its postcode centroid rounded to 10 km (48 positions).
- Crowded marks are pushed apart: by 0.8 mm at the median and 3.2 mm at most (about 46 km).
- The key spells out the groups, with examples from recorded site use:
  - other inpatient (26): 19 mental health, 4 community hospitals with beds, 3 other;
  - other clinical (40): 12 clinics or treatment centres, 15 general healthcare, 6 community
    clinics without beds, 3 day hospitals, 4 other.

**b**
- Main split: estimation 1 Jun 2023 – 30 Jan 2025; validation 1 Feb – 30 Mar 2025; test
  1 Apr 2025 – 8 May 2026; 31 Jan and 31 Mar left as one-day gaps.
- Five labelled coverage lines: grid demand; estates returns (three financial years); calendar
  with 31 weekday bank holidays (11 in the test); weather (1,249 daily 00 UTC runs); visits 2024.

**c**
- Same anonymous inpatient site and model (Chronos-3 Large, meter history only), now issued
  **16:30 Thursday 30 April 2026**: the week includes Sat 2 – Sun 3 May and the bank holiday
  Monday 4 May (replaces the brief's 6 October issue at Nicolas's request).
- Chosen by rule from the test-period bank-holiday weeks (`fig1/example_holiday_week.py` lists
  all nine): complete, highest 80 % coverage of the candidates.
- 129 history and 336 forecast half-hours; 5 of 103 levels drawn; weekend and bank-holiday
  shading as Fig. 3c.
- Production check: **312 of 336** readings inside the 80 % band; the week's mean CRPS is
  0.071 kWh. On the bank holiday, the forecast from history alone expects a normal Monday
  (08:00–18:00 median 1.41 kWh against 1.07 observed).

**d (inputs at the issue of c)**
- One time axis, 14 days before to 7 days after the issue; the vertical line is the issue.
- Meter history before the issue only.
- Calendar: three weekends and the bank holiday, shaded as c.
- Temperature forecast: the model input (ECMWF ensemble control member of the 00 UTC run; each
  day's own run before the issue, the issue day's run after it), with the central 50 % and 80 %
  of the 51 members of the same runs (blue). The 80 % range widens from 0.9 °C on day 1
  to 4.5 °C on day 7.
- Typical temperature: the control input (mean of the 31 runs centred one year earlier, same
  lead) with the 10th–90th percentile of those 31 values (7.0 °C wide on average).
- Both temperature rows share one scale. Checked in `fig1/inputs_example.py` against the models'
  own input code (`hospital_rolling/frozen.values`) to 10⁻⁴ °C; member 0 equals the control.
- Earlier visits (`fig1/visits_example.py`): median of 23 sites, % of each site's ordinary-weekday
  mean in 2024, for the same weeks of 2024 (728 days earlier: weekdays match, and 6 May 2024 matches
  the bank holiday of 4 May 2026). The line ends on the last full day known at the issue, as in the
  models (a day's total arrives at 16:30 the next day).
- Axis width and key position as in c. Issue times dropped and the right column removed (Nicolas,
  22 December).

**e (forecasting models, one real week)**
- Four plots (168 × 44 mm), one line each on how the model works. Real readings and the paper's own
  seven-day forecasts at the site of c and d; nothing synthetic. Black: readings before and after
  the issue; blue: median and central 80 % interval; legend under the plots.
- Issue 16:30 Thursday 9 April 2026. The week before holds Good Friday and Easter Monday; the week
  after is ordinary. **Chosen because the models differ visibly**, from seven candidate weeks, not
  at random.
- Previous week, climatology and LightGBM are replayed from the saved benchmark fits (medians match
  the archived errors); Chronos-3 Large is the native cache (`fig1/example_models.py`).
- Drawn as 2.5-hour centred means for legibility (stated in the caption). Scores use the raw values.
- MAE as % of the site's mean, this week (all 399 daily issues at this site): previous week 14.6
  (16.4), climatology 9.4 (13.4), LightGBM 10.0 (13.0), Chronos-3 Large 7.1 (11.5). Climatology
  edges LightGBM here, unlike the usual order at this site and across the 77 sites.
- Chronos-3 Large's 80 % interval holds 95 % of the readings this week (too wide), the others 57 to
  77 %.
- Caption e in `profiles/revision` still describes an earlier version (synthetic series, dark
  segments).

## Figure 2

New layout at Nicolas's request (details in `fig2/NOTES.md`):
- **a** (168 × 68 mm) day profiles: day types as columns, service groups as rows (506 ordinary
  weekdays, 105 Saturdays, 100 Sundays, 16 weekday bank holidays).
- **b–d** (3 × 54 × 50 mm) on one log kW axis: demand by site type (77), against gross internal
  area (62), against agreed electrical capacity (51, from ERIC 2023/24: 10 recorded zero,
  1 not applicable, 15 without a return; none filled).
- One key for b–d: service group, CHP (ring = reported units, filled = zero, open = unknown).
- **e** reserved, 50.5 mm, content not yet chosen; thin grey frame is proof scaffolding.
- The map moved to Fig. 1a; the split of the 26 other inpatient sites is dropped from b.

## Figure 3

- a: integrated artwork. b: ensemble bands now blue, in the tones of Fig. 1d. c: legend for weekend
  and bank-holiday shading added (4 mm taller). `fig3/` runs the unchanged `../figure3` scripts.
- c keeps purple (visits) and grey (grid demand) interquartile bands, which tell the two series
  apart; whether they should also be blue is open.
- Sizes: 86 × 90, 78 × 90 and 168 × 48 mm.
- The dashed line for the map's time (12:00 UTC, 1 July) is drawn in all four traces of 3b.
- Map value 28.955 °C (brief; recomputed 28.954 °C, interpolation) against trace 28.937 °C.
- The five corrected rainfall increments are listed in `../figure3/NOTES.md`.

## Figures 4 and 5

Audited line by line against the Figs 3–5 brief (`README.md`, 22 December): all compliant, no
artwork changed; requirement-by-requirement status in `checks_fig345.md`. The cadence switch now
also asserts the shared first issue (31 Mar 2025 16:30) and, for six-hourly, 1,596 issues and
38,237,341 errors per method. See `fig4/NOTES.md` and `fig5/NOTES.md`. Every check number in the brief reproduces and is
asserted, including:

**Figure 4**
- Chronos-3 Large CRPS: 8.01 (7.75–8.28) on day 1, 10.98 (10.48–11.64) on day 7.
- Reliability reaches −11.33 pp.

**Figure 5**
- Rank correlation with floor area: +0.885 (kW) and −0.217 (%).
- Tue 9.06 %, Sun 5.28 %, bank holidays 11.88 % over 11 dates.
- Lowest-CRPS counts 60 and 41, median gaps 0.037 and 0.076 points.
- 5d fits on the page.

## Open decision

**Fig. 1a ties service group to 10 km positions.** Fig. 2b shows only counts there. A mark for an
acute hospital in a 10 km cell may identify that hospital. Before publication, confirm this is
allowed. The alternative is to group the marks by NHS region.

## Text that needs updating (integrated `main.tex` and `supplements.tex`)

**Figure 1**
- `main.tex` 162 and 431: "leads of 1, 2, 7 and 14 days (Fig. 1)" no longer matches the
  seven-day design of Figs 1 and 4.
- `main.tex` 170–171 (caption c, d) and 221 ("At 16:30 on Monday 6 October …"): the example is
  now 16:30 Thursday 30 April 2026; d is now the inputs and e the methods; the verification
  half-hours are gone. `supplements.tex` 889 cites Fig. 1c.

**Figure 2** (from `fig2/NOTES.md`)
- `main.tex` 180 (2a,b → 2b; the map is now Fig. 1a), 182 (2d → 2c, 2e → 2d), 186 (2c → 2a),
  212 (Fig. 3 caption: "locations in Fig. 2b" → Fig. 1a).
- `supplements.tex` 145 (2a,d → 2b–d; 2e → 2d) and 162 (2c → 2a).
- The map credit (ONS, OS Crown copyright) moves from the Fig. 2 to the Fig. 1 caption.

**Figure 4**
- 221: "Fig. 4a shows separate day-ahead forecasts" refers to the old fan, which is removed. The
  sentence on Fig. 1c can stay.
- 225 (old 4b), 227 (old 4d, LightGBM fitted once) and 229 (old 4c, history; "2.92 points fourteen
  days ahead") cite panels that are removed or replaced.
- 306: "On Thursday in Fig. 4a" also refers to the removed fan.
- 263 sits in the old benchmark caption, which the writer replaces.

**Later figures**
- 274–288 (covariates a–d) and 383–391 (trusts a–c) renumber to Figs 6 and 7 through `\ref`.
- The display numbers in both preambles need fig:errors = 5, fig:covariates = 6 and
  fig:trusts = 7.
- `supplements.tex` 182 and 259 (covariates c, d), 889 (Fig. 1c) and 895 (trusts c) follow the
  display numbers.

**Figure 5**
- No text cites it yet.

## Data handling

- Values of the anonymous example and per-site plot values stay in `fig1/private/`,
  `fig2/private/` and `fig5/private/`, on this machine.
- Public-facing CSVs in `out/` hold aggregates only. No coordinates are exported.
- Nothing is sent to S3.

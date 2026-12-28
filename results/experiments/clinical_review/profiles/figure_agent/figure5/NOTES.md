# Figure 5, first proof: variation in forecast errors across sites and days

Brief: `../forecasting.md` section 2 (21 December 2026), shared rules in `../README.md`. Working copy only:
`profiles/revision`, the briefs and the other figure folders are unchanged. Captions are left to the writer.

## Files

| | |
|---|---|
| `_fig5.py` | paths, style import (draft `_nature`/`_framework`, read-only), shared row geometry, CHP marks, site table with checks |
| `fig5a_area.py`, `fig5b_width.py`, `fig5c_weekday.py` | one script per panel; `out/` holds vector PDF, 600 dpi PNG and plotted data |
| `build_proof.py` | renders the panels and inserts one new float after `fig:benchmark` in a temp copy of the article |
| `proof/` | `main.pdf`, `figure5_page.pdf` (A4 at print size), `figure5_page.png`, `figure5_page_grey.png` |

Build result: new figure numbered **5**, on **page 9**. The working copy has **23 pages** against 22, because a
float is added and nothing is removed. No overfull boxes or missing panels. The placeholder caption is 40 mm.
The figure is new; the old benchmark (Fig. 4) and covariate figures are unchanged. Following floats renumber
automatically. With the Figure 3 fork's extra descriptive figure also inserted, this would become Fig. 6, so
number by subject as the brief says.

Sizes: a and b 81 × 56 mm each, sharing the vertical CRPS scale and geometry; c 168 × 47 mm. Liberation Sans
7/6.5 pt. Service colours and shapes are `_nature.GROUP3`/`GROUP3_MARKER`; CHP marks are monochrome.

## Common definitions

- **Forecast scored everywhere:** day-ahead Chronos-3 Large with up to 32,768 half-hours of meter history,
  the bank-holiday flag and the issued temperature forecast, all 103 native quantile levels
  (`large_c32768_temp_103`).
  - Test period: 1 June 2025–8 May 2026.
  - Clock-change days are excluded.
- **Normalisation:** CRPS (and the width in b) is a percentage of the site's mean half-hour grid demand over
  1 June 2023–30 March 2025. Lower is better.
- **Averaging:** each site averages its observed half-hours, then sites are weighted equally.
- **Check that the site scores are this model:**
  - `sites/internal_points.csv` reproduces the README service means 10.18 / 7.63 / 7.50 and the overall 7.93.
  - `site_analysis.export` writes `crps` from `scores[NATIVE]`, where `NATIVE = large_c32768_temp_103`.
- **Sources:** existing site summaries only. No new fits, forecasts or scores. `internal_points.csv` is the
  unlabelled local plotting table; the README says it can identify rare sites and must stay local.

## a · Buildings

- **Data:** `sites/internal_points.csv`, 77 sites.
- **Axes:**
  - Horizontal: 2023/24 ERIC gross internal area, m², log scale, rounded to 3 significant figures for
    plotting and export.
  - Vertical: site CRPS, log scale, 0.9–40, shared with b.
- **CHP marks** (as the brief specifies):
  - filled black circle: reported zero units;
  - open circle: reported units;
  - grey cross: unknown.
- **Checks passed:**
  - 62 sites with area: 46 zero, 11 units, 5 unknown.
  - The other 15 have no usable area. All are other clinical and CHP unknown. They sit in the detached
    "Not reported" strip, on the same vertical scale, spread sideways only to avoid overlap.
  - All 77 are visible. There is no fitted line.
- **Reproduced:** Spearman(area, normalised CRPS) = **−0.205** and Spearman(area, CRPS in kWh) = **0.883**
  (62 sites), as in `sites/README.md`.
- **Inconsistency with Figure 2 (not changed):** `figure2/` draws CHP differently.
  - Figure 2: reported units = filled service symbol with a dark ring; zero = filled; unknown = open symbol.
  - Here, an open circle means reported units, so "open" means opposite things in the two figures.
  - One encoding should be chosen for both. My suggestion is this brief's monochrome set, since it does not
    depend on service colour.

## b · Anticipating error

- **Horizontal (earlier width):**
  - Day-ahead Chronos-3 Large with the bank-holiday flag, no temperature, 13 archived levels
    (`large_c32768_flag`, confirmation archive).
  - Mean width of the central 80% interval (10th–90th percentile) over all 48 predicted half-hours of every
    eligible ordinary-length day, 1 June 2024–30 May 2025, including days with later meter gaps
    (`site_analysis.attach_groups`).
  - Same denominator as the vertical axis. Log scale.
- **Vertical (later CRPS):** the temperature model at 103 levels, test period, same scale as a.
- **Marks:** one per site (77), in service colours and shapes. No fitted line.
- **Reproduced:**
  - Spearman **0.901**, equal to `width_check.csv` (`large_c32768_temp_103`, fixed scaling).
  - Thirds by earlier width: **3.51 / 7.73 / 12.54** (26 / 25 / 26 sites).
- **Within and across models, for the supplement** (all from `width_check.csv`, earlier width always from the
  holiday model):
  - later CRPS of the holiday model itself: 0.896;
  - LightGBM with temperature: 0.920;
  - weekly analogue: 0.917;
  - later-period denominator: 0.928.

  A figure is not drawn yet.
- The brief's point that the outer thirds have near-identical 80% coverage but very different widths
  (81.18% vs 81.32%; widths 15.52 vs 55.39) belongs in the text. It is not drawn.

## c · Calendar

- **Data:** `sites/weekday.csv` (`site_analysis.run`), the temperature model at 103 levels.
- **Facets:** one per service class.
  - Mark: mean over the class's sites.
  - Vertical bar: interquartile range of site means.
  - A thin line joins Monday to Sunday.
- **Reference:** the mean over all 77 sites, drawn as the draft's dashed grey reference line in every facet.
- **Bank holidays:**
  - Removed from ordinary weekdays (the code excludes `holiday` from the weekday averages).
  - Shown as a separate column pooling the **seven** test weekday bank holidays. These dates are shared by all
    sites: 25 Aug, 25 and 26 Dec 2025, and 1 Jan, 3 Apr, 6 Apr and 4 May 2026.
  - That is 516 site-days, with 77, 75, 75, 75, 75, 74 and 65 sites per date. The dates were counted in
    memory from the case table.
- **Reproduced:** all-site Sunday **5.41** and Wednesday **9.14**; bank holidays 7.13.
- **Not shown:** individual holidays. The only per-date holiday scores (`calendar/fig3a_holiday_dates_data.csv`)
  are for the history-only and flag models, not this one. To show the seven events separately, the writer or
  analyst needs per-date, all-site (and per-class) CRPS for `large_c32768_temp_103`.
- **Not drawn:** the Fig. 2 demand profiles.

## d · Warnings within a site (left out)

- **Why:** `sites/width_alerts.csv` holds only aggregates. Examples: 74 sites, 71 higher on flagged days;
  6.98 → 11.15; difference 95% range 3.11–5.37; trust-deletion range 3.82–4.40. `site_width.at_issue` builds
  the per-site ordinary/flagged means in memory but does not save them. `width_pairs.csv` is the separate
  retrospective widest/narrowest pairing, not the at-issue rule.
- **Anonymised summary needed:** for `large_c32768_temp_103`, one shuffled row per eligible site (74) with:
  - service class;
  - ordinary and flagged mean CRPS, both 103 levels;
  - ordinary and flagged days;
  - optionally ordinary and flagged mean width and coverage.

  No site key or trust. A small export added to `site_width.at_issue` (its `low`/`high` frames) would supply
  it, and the paired interval already exists.

## Departures and choices

1. **Log vertical scale for CRPS in a and b.** Site CRPS spans 1.10–31.7; on a linear axis most sites crowd
   below 12. The brief did not specify a scale.
2. **Three panels, not four.** d is left out, as above. c spans the full width, with faceting by service so
   that classes do not overplot.
3. **Spread in c:** the interquartile range across sites is added, following the house preference for
   distributions over sparse lines. The mean is what the brief asks for.
4. **Axis wording:** "CRPS (% of mean grid demand)" and "Earlier 80% interval width (% of mean grid demand)".
   These are local strings, because the draft's `_nature.LABELS["crps"]` still says "import". The CHP key
   reads "zero CHP units / CHP units / CHP unknown".

## For the writer

- The caption should state the denominators, periods and models of b's two axes, and the meaning of the
  strip in a. It should also say that the bank-holiday column pools seven shared dates, and that lower is
  better.
- Interval widths here are predictive (80%); no confidence intervals are drawn.

## Exports

- The `out/*_data.csv` files hold:
  - per-site rounded area (3 s.f.), CHP state and CRPS (a);
  - service, earlier width (1 dp) and CRPS (b);
  - class-level aggregates (c).
- There is no site key, trust, location, raw panel or cache, and rows are sorted, not in roster order.
- a and b can be joined on CRPS, which links service, area and CHP. That is the same combination already
  public in Fig. 2d, but keep these files local.

# Figure 2 · new layout (user's plan, 22 December 2026)

The map is gone: Fig. 1a now carries the England map. The day-type profiles lead the figure. Demand by site type, floor area and capacity follow side by side, with one common key. A full-width row is held for a panel e that has not been chosen yet. The artwork has changed; the manuscript text and the caption have not. The earlier proof in `../../figure2/` is untouched, and all of its code is imported read-only.

## Panels

| New | Was | Size (mm) | Content | n |
|---|---|---|---|---|
| a | 2c (full width) | 168 × 68 | Day profiles by site group: a grid with day types as columns and groups as rows | 77 sites (11/26/40); 506 ordinary weekdays, 105 Saturdays, 100 Sundays, 16 weekday bank holidays |
| b | 2a | 54 × 50 | Mean grid demand by site type, one mark per site, log scale | 77 sites |
| c | 2d | 54 × 50 | Mean grid demand against gross internal area (ERIC 2023/24) | 62 sites |
| d | data of the optional 2e | 54 × 50 | Mean grid demand against agreed electrical capacity (ERIC 2023/24) | 51 sites |
| key | key of 2d | 168 × 9.5 | Site type (colour and shape) and CHP state (ring, fill, open face); no letter | — |
| e | — | 168 × 50.5 reserved | Empty, with a thin grey frame (proof scaffolding only) | — |

- **Shared axis.** b, c and d share one vertical axis: mean grid demand in kW, log scale, 0.2–3,000. They also have identical margins (left 13, right 2.5, top 2, bottom 10 mm), so a site sits at the same height in all three.
- **Axis labels.** Each of b, c and d keeps its own y-axis label so that every panel stands alone.

## Changes in content and form

1. **a** is redrawn as small multiples.
   - Each day type has its own axes, with hour ticks every 6 h. The ticks at 0, 6, 12 and 18 are labelled on the bottom row; 24 is left unlabelled so that it does not run into the 0 of the next day type.
   - The day types are named once, as column headings.
   - The x label is now "Hour of day (local time)". It was "Day type, each from 00:00 to 24:00 local time".
   - The values are unchanged: the plotted aggregates equal the earlier panel's data file (tolerance 0.001).
2. **b** is turned upright: site groups are columns and kW is on the vertical axis, so that it aligns with c and d.
   - Overlapping marks are spread sideways by a deterministic swarm computed on print-size distances. Vertical positions are exact. The widest offset is 5.9 mm, from the acute hospitals' CHP rings.
   - **Departure:** the earlier rows split the 26 other inpatient sites into 4 community hospitals, 19 mental health sites and 3 mixed or other. That split does not fit five columns in 54 mm, so it is no longer drawn. The text (main.tex line 180) already states it; the caption can carry it too.
3. **CHP state now appears in b as well.** Previously it was shown only in the area panel. This way the common key holds for b, c and d alike.
   - Across all 77 sites, 11 report CHP units (8 acute, 2 other inpatient, 1 other clinical), 46 report zero and 20 are unknown (0, 1 and 19). The 20 unknown are 5 sites marked not applicable plus 15 without a return.
   - At the 62 sites with floor area: 11 report units, 46 zero and 5 are unknown.
   - At the 51 sites with capacity: 10 report units, 38 zero and 3 are unknown.
4. **d is a new view of existing data.** It plots demand against capacity, where the earlier optional e showed capacity by group. No line of equal kW and kVA is drawn; see the caveats below.
5. **Key wording.** "Acute hospitals", "Other inpatient sites", "Other clinical sites"; "CHP units reported", "Zero CHP units reported", "CHP status unknown". Each CHP entry shows the three group symbols in that state.

## Capacity (d): data checks and caveats

- **Source.** The ERIC 2023/24 site return, field "agreed electrical capacity" (kVA), read with `estate.load_eric` and reindexed to the 77 sites. There is one value per site. No meter-level capacity exists; the 84 meters are summed per site for demand.
- **Plotted.** Positive capacity only: 51 sites.
  - By group: 11 of 11 acute hospitals, 19 of 26 other inpatient sites, 21 of 40 other clinical sites.
  - Range 40–8,000 kVA; overall median 210 kVA.
  - All 51 also have floor area. Asserted in the earlier proof's `capacity()`.
- **Excluded: 26 sites.**
  - 10 recorded zero.
  - 1 recorded "Not Applicable".
  - 15 have no 2023/24 return.
  - Nothing is filled or interpolated.
- **Caveats.**
  1. The value is a contracted capacity and may cover several connections.
  2. The meters may cover only part of a site.
  3. The capacity is in kVA, while demand is in kW.
  4. Capacity is for 2023/24, while demand covers June 2023 to May 2025.

  So the axes are not commensurate. No utilisation line is drawn, and no site is classed as constrained.
- **Group medians.** Unchanged from the earlier proof: 3,429, 165 and 118 kVA.
- **Rank correlations, for the writer (not drawn).** Spearman ρ between mean grid demand and floor area is 0.90 (62 sites); between mean grid demand and capacity it is 0.82 (51 sites).

## Reserved e

- **Height.** 50.5 mm, across the full text width, with the panel letter line above.
- **How it was measured.** The figure was compiled with a 240 mm reservation; LaTeX's "Float too large for page by X" message gives the room: 51.45 mm with the `fig:data` caption reserved at its current measured height. The page keeps 0.95 mm of slack.
- **Re-measuring.** `build_page.py` re-measures on every run and fails if `E_HEIGHT_MM` is no longer 0.5–2.5 mm below the room. A longer caption, or a taller a, will shrink e.

## Page check (`build_page.py`)

- **Result.** Figure 2 stays on page 5, and the document stays at 21 pages; the untouched copy also has 21 pages with Figure 2 on page 5.
- **Clean log.** No overfull box, oversized float, undefined or duplicated label, or missing panel.
- **Outputs.** `proof/figure2_page.pdf`, `_grey.pdf` (Ghostscript conversion) and 150-dpi PNGs, plus `proof/page_check.json`.
- **Inspection.** Checked at 300–400 dpi in colour and in grey.
  - Groups stay distinct by shape, and CHP states by ring, fill and open face.
  - No labels collide.
  - The group names in a clear the hour ticks of the row above.

## Hook for the combined proof (`../build_proof.py`, not edited here)

- `from proof_edit import PANELS, edit_fig2`.
- Apply `edit_fig2` before the caption reservation, and copy `out/<name>.pdf` for each name in `PANELS` to `figures/`.
- The combined build currently checks the Fig. 2 artwork byte for byte against `../../figure2/out`. That check must go, or point here.

## Text references to update (not edited)

| Location | Currently | New |
|---|---|---|
| `main.tex` 180 | Fig. 2a,b (services and map) | 2b; the map is now Fig. 1a |
| `main.tex` 182 | Fig. 2d (floor area) | 2c |
| `main.tex` 182 | Fig. 2e (capacity by group) | 2d, now drawn against demand |
| `main.tex` 186 | Fig. 2c (profiles) | 2a |
| `main.tex` 212 (Fig. 3 caption, a) | "Dots mark the locations in Fig. 2b" | the locations are now in Fig. 1a, where marks are moved apart, not the 48 rounded cells |
| `supplements.tex` 145 | Fig. 2a,d (mean power) | 2b–d |
| `supplements.tex` 145 | Fig. 2e (capacity exclusions) | 2d |
| `supplements.tex` 162 | Fig. 2c (profiles) | 2a |

- **Caption.** The Fig. 2 caption (main.tex 200–205) needs rewriting in the new order.
- **Map credit.** "Boundaries from the Office for National Statistics. Contains OS data © Crown copyright and database right." moves with the map to the Fig. 1 caption.
- **Rings and open symbols.** The caption sentences on rings and open symbols now apply to b, c and d.

## Data handling

- **Public files.** `out/*_data.csv` hold aggregates only:
  - per group: n, CHP counts, and the 25th, 50th and 75th percentiles of the plotted values, to 3 significant figures (no minimum or maximum, because those are single sites);
  - for a, the per-half-hour median and interquartile range across sites.
- **Private files.** Per-site plotted values are in `private/` (directory 700, files 600), with no identifiers and sorted within groups. The cached per-site join `private/sites.csv` is in roster order, so it stays local.
- **Elsewhere.** Nothing is written outside `current/fig2/`.

## Files

| File | Role |
|---|---|
| `_fig2_shared.py` | Paths, sizes, CHP marks, cached per-site table and aggregate summaries. `python _fig2_shared.py --refresh` rebuilds the cache through the earlier proof's `sites()`. |
| `fig2a_profiles.py`, `fig2b_services.py`, `fig2c_area.py`, `fig2d_capacity.py`, `fig2_key.py` | Panels. Each writes `out/<name>.pdf`, `.png` and `_data.csv`. |
| `proof_edit.py` | `PANELS`, `E_HEIGHT_MM` and `edit_fig2(tex)`. |
| `build_page.py` | The page check (`--render` redraws the panels first). |

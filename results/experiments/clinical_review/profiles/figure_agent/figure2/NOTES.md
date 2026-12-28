# Figure 2 · technical notes for the manuscript writer

Proof of Figure 2 (electricity demand across clinical sites), built 21 December 2026 from the figure brief in `../README.md`. The artwork has changed; the manuscript text and the caption have not. The proof uses a placeholder caption that keeps only the existing map credit, word for word.

## Panels

| New | Was | Status | Content |
|---|---|---|---|
| a | 2b | moved, redrawn | Mean grid demand (kW) per site, log scale, rows by clinical service |
| b | 2a | moved, unchanged in substance | Map of masked site counts, NHS England region outlines |
| c | 2d | moved, redrawn | Day profiles in % of the weekday mean, by service group |
| d | 2c | moved, redrawn | Mean grid demand against gross internal area, with three CHP states |
| e | — | new, optional | Agreed electrical capacity (kVA) by service group |

There are two layouts. Both keep Figure 2 on page 5, and the document stays at 22 pages:
- **without e**: a | b, then c (half width) | d.
- **with e**: a | b, then c at full width, then d | e.

## Sample, units and period

- **Sites.** 77 sites from 18 trusts, in three service groups: 11 acute hospitals, 26 other inpatient sites and 40 other clinical sites.
  - Panel a splits the 26 into community hospitals with beds (4), mental health (19) and mixed or other inpatient (3).
- **Mean grid demand (a, d).** 2 × the mean half-hourly kWh from June 2023 to May 2025, with clock-change days included. This is the calculation in the original panels.
  - It reproduces the frozen plotted data of old 2b (per service class) and old 2c (area–power pairs), to a relative tolerance of 2 × 10⁻⁵.
  - The newer helper `estate_patterns.observed()` excludes clock-change days, so its values differ by up to 0.47 % (2.07 kW at most). I plotted the original values in both a and d so the two panels agree. `observed()` supplies only the floor areas and CHP states.
  - Panel a spans 0.30 to 1,508 kW.
- **Map (b).** Postcode centroids are rounded to 10 km on the British National Grid, giving 48 positions for 77 sites in six NHS England regions (January 2024 boundaries). Circle area is proportional to the number of sites, with a size key for 1, 2 and 5 sites.
- **Day profiles (c).** Each site is divided by its own mean on ordinary weekdays (the dashed 100 % line). Each group shows the median line and the interquartile band across sites.
  - The four day types cover 506 ordinary weekdays, 105 Saturdays, 100 Sundays and 16 weekday bank holidays.
  - Each day runs from midnight to midnight. All strips share a vertical scale of 40–170 %.
  - The values are the original estimates, asserted against the frozen aggregates.
- **Floor area (d).** Gross internal area (m²) from the 2023/24 NHS estates returns (ERIC), for 62 sites. 15 sites have no return.

## CHP states (d)

At the 62 sites with floor area:

| State | Sites | Mark |
|---|---|---|
| Reported units | 11 | filled symbol with a dark outer ring |
| Reported zero | 46 | filled symbol |
| Unknown (blank or not applicable in the return) | 5 | open symbol |

- Across all 77 sites, CHP status is unknown at 20 (these 5 plus the 15 without a return).
- The old flag counted unknown sites as having no CHP. The current caption sentence "Filled symbols include 20 sites with unknown status" no longer applies.
- Panel a no longer shows CHP. This is the brief's simpler option: a is about services, and CHP appears only in d.

## Capacity (e)

Agreed (contracted) electrical capacity, positive `capacity_kva` in the ERIC 2023/24 site returns.

- **Sample.** 51 sites:
  - 11 of 11 acute hospitals
  - 19 of 26 other inpatient sites
  - 21 of 40 other clinical sites
- **Range.** 40–8,000 kVA, overall median 210.
- **Group medians.**
  - Acute hospitals: 3,429 kVA (800–8,000).
  - Other inpatient sites: 165 kVA (58–510).
  - Other clinical sites: 118 kVA (40–500).
  - Each median is drawn as a short vertical line.
- **Floor area.** All 51 sites also have floor area.
- **Excluded (26 sites).**
  - 10 report zero.
  - 1 reports not applicable.
  - 15 have no return.
- **Caveats.**
  - A return may sum several connections.
  - kVA is never placed on the same axis as kW.
  - No site is classed as overloaded.
- **Not done.** Building energy ratings, offered as a supplementary option, were not produced.

## Departures from the brief

1. **Service labels.** Rows in a and strips in c are named in words, in ink, next to a coloured group symbol rather than in coloured text. This follows the house rule of text in ink only.
2. **CHP in a.** Not encoded in a (the brief's simpler option).
3. **Unknown CHP in d.** Drawn as an open symbol rather than a grey tick. It stays legible in greyscale and needs no extra mark type.
4. **Rug.** No marginal rug on the area axis.
5. **Day-type names.** The half-width c (layout without e) keeps the original short names (weekday, Saturday, Sunday, bank holiday). The full-width c uses "Ordinary weekdays … Weekday bank holidays".
6. **Panel e margin.** Panel e uses the same bottom margin as d, so the axes align, leaving the space under e empty.

## Text references to update after reordering (not edited)

| Location | Currently refers to | Change to |
|---|---|---|
| `main.tex` line 180 | Fig. 2a,b (map and services) | stays 2a,b |
| `main.tex` line 182 | Fig. 2c (floor area) | 2d |
| `main.tex` line 186 | Fig. 2d (profiles) | 2c |
| `main.tex` line 299 | Fig. 2a (the 48 locations, weather-map caption) | 2b |
| `supplements.tex` line 144 | Fig. 2b (mean power) | 2a |
| `supplements.tex` line 161 | Fig. 2d (profiles) | 2c |

- The current Figure 2 caption calls the map a, the services b, the area c and the profiles d, so it needs rewriting in the new order.
- The axes now say "grid demand" where the old ones said "import".

## Checks run

- **Counts.** All asserted in code:
  - service groups 40/26/11; service classes 11/4/19/3/40;
  - CHP 11/46/5 at 62 sites, 20 unknown across 77;
  - capacity 51 = 11/19/21, range 40–8,000, median 210, exclusions 10/1/15;
  - day counts 506/105/100/16;
  - 48 map positions, 77 sites.
- **Mean power.** Matches the frozen data of the original panels (see above).
- **Exports.** The data files contain no site or trust identifiers, postcodes or precise coordinates:
  - rows are sorted within groups, not in roster order;
  - map positions are the 10 km cells;
  - floor area is rounded to 3 significant figures (largest shift 0.0022 decades);
  - capacity is rounded to 2 significant figures.
- **Proofs.** Both layouts compile with no overfull boxes and no missing panels; Figure 2 is on page 5 of 22.
- **Visual check.** Every proof page was inspected at print size and in greyscale. Groups stay distinct by shape, and CHP states by ring, fill and open face.

## Credits

- **Map.** Keep in the caption: "Boundaries from the Office for National Statistics. Contains OS data © Crown copyright and database right."
- **Visit data.** None in this figure, so no provider acknowledgement is needed here.

## Files

- **Panel scripts.**
  - `fig2a_services.py`, `fig2b_map.py`, `fig2c_profiles.py` (half and full width), `fig2d_area.py`, `fig2e_capacity.py`.
  - They share `_fig2.py`, which joins the sources and asserts every count above.
  - Each writes a print-size PDF, a 600 dpi PNG and a plotted-data CSV to `out/`.
- **Proof builder.** `build_proof.py` (`--redraw` reruns the panels first) writes to `proof/`:
  - `main_<layout>.pdf`
  - `page5_<layout>.pdf` / `.png` / `_grey.png`
  - `page5_current_vs_<layout>.pdf` / `.png` (A3, current page beside the proof)
- **Running.** Use the project venv at nice 19 with BLAS threads at 1. `_fig2.sites()` takes a few minutes because `observed()` is slow.

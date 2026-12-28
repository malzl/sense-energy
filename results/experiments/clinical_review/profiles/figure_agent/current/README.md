# Current figure instructions

**New proof request** · [Geography and hospital electricity demand](geography_brief.md). The article now includes a descriptive comparison on page 6. Return new artwork and a suggested caption separately for review.

Base future proofs on the [live article](../../revision/main.tex) and [supplement](../../revision/supplements.tex). The 22 December 2026, 17:13 UTC update is integrated. [Figure 3](../../revision/figure3.pdf) includes the CHP and day-type panels. [Figure 4](../../revision/figure4.pdf) includes direct peaks, earlier variation and exceedances. Use [figures34.py](figures34.py) and [out34](out34/) for the five revised panels. The older layout requests are archived. Return a proposed caption and a separate proof for each new artwork change.

## Earlier instructions for reference only

**22 December 2026 · This brief covers Figures 3–5 only.** Start from the [integrated article](../integrated/main.pdf) and [its LaTeX source](../integrated/main.tex). Preserve the earlier proofs, `integrated/` and `profiles/revision/`. Build a separate review copy under `current/proof/`. I will write the captions after seeing the pages.

| Figure | Work now | Visual reference |
|---|---|---|
| 3 · Weather and visits | Keep the three-panel composition. | [Weather and visits page](../figure3/proof/figure3_page.pdf) |
| 4 · How well can we forecast the next week? | Use the real daily results for a first proof. Replace b and c. | [Earlier proportions](../figure4/proof/figure4_page.pdf) |
| 5 · Where do errors concentrate? | Use the real daily results. Add a compact fourth panel if it fits. | [Earlier proportions](../figure5/proof/figure5_page.pdf) |

**For Figures 4 and 5, use the [daily forecast tables](data/24h/) for the first proof.** They cover all seven lead days for the revised test period from 1 April 2025 to 8 May 2026. Mark the review sheet or file name “Daily issue at 16:30 · layout proof”. Keep that production note outside the artwork. The intended main comparison is six-hourly. Rebuild Figures 4 and 5 together when the complete six-hourly tables are available. Never fill gaps by interpolation, combine refresh intervals, or borrow results from the earlier June split.

## Common design

Keep the visual language of the integrated article. Use its 168 mm grid, Liberation Sans at 7 pt with 6.5 pt ticks, existing line weights, plain lower-case panel letters and [shared style definitions](../../../../../papers/clinical_forecasting/focused/figure_code/_nature.py). Use black type, direct labels and one compact key per visual encoding. Avoid panel headings, explanatory boxes, decorative icons and repeated legends. Keep the question and interpretation in the caption and Results. No internal paper stages or workstream names on the page.

In Figure 5, follow the latest service symbols and colours in the site profiles. The current key uses orange circles for the 11 acute hospitals, ochre squares for the 26 other inpatient sites and black triangles for the 40 other clinical sites. For CHP, keep a dark ring around a filled service symbol for reported units, a plain filled symbol for reported zero and an open symbol for unknown. Use separate model colours in the forecasting panels. Check line styles and symbols in greyscale.

## Figure 3 · Weather and visitation

    a  Temperature map                     b  Four local ensemble traces
    c  Daily footfall above half-hourly demand on the same calendar

Reuse the [three vector panels](../figure3/out/) and [source and credit notes](../figure3/NOTES.md). Keep the map at 86 × 90 mm, traces at 78 × 90 mm and the paired activity display at 168 × 44 mm.

- **a, b.** The 00 UTC run of 30 June 2025 is shown at +36 h on the map, noon UTC on 1 July. Mark that instant across all four local traces. Keep the first 48 h of this one run. The point serves 13 sites in three trusts. Show the 51-member median and central 50% and 80% bands for temperature, downward solar irradiance, six-hour rainfall and 10 m wind speed. The map and traces use different grids. At the selected point the interpolated map value is 28.955 °C and the trace gives 28.937 °C. Log the five corrected tiny negative rainfall increments in the notes. The forecasting study uses weather inputs out to seven days.
- **c.** Preserve the 15 complete sites over 20 May–2 June 2024. Keep daily visits stepped, and demand half-hourly. Each series has its own ordinary weekday denominator. Keep shared weekend shading and the darker 27 May bank holiday. The traces show different weekend reductions. Footfall cannot identify within-day arrivals or occupancy.
- Retain ONS, OS, Natural Earth, ECMWF and Oxford Partnership credits from the integrated article. Preserve “Contains ECMWF open data”, CC BY 4.0, and the full provider acknowledgement in the source notes. No extra spatial or air-quality panel on this pass.

## Figure 4 · Forecast accuracy and uncertainty over a week

    a  Mean CRPS with 95% confidence intervals, elapsed days 1–7
    b  Median forecast MAE    c  Coverage and width    d  Quantile reliability

Use the old 168 × 58 mm top panel and three aligned 54 mm columns below. The [old Figure 4](../figure4/NOTES.md) supplies dimensions only. Replace its 13-level cache, isolated leads and history-length comparisons. The four curves use meter history alone. Give each a distinct style and use the same order throughout.

| Data key | Direct label | Day 1 CRPS | Day 7 CRPS | Weekly 80% coverage | Weekly width |
|---|---|---:|---:|---:|---:|
| `cpu_lastweek` | Previous week | 15.66 | 15.70 | 76.59% | 55.35 |
| `cpu_ewma` | Eight-week weighted mean | 14.71 | 14.68 | 72.49% | 48.85 |
| `cpu_uni` | LightGBM | 11.66 | 13.66 | 75.47% | 45.49 |
| `large` | Chronos-3 Large | 8.01 | 10.98 | 82.68% | 45.29 |

These are **daily-issue proof checks**. Scores, errors and interval widths here are percentages of each site's mean grid demand during estimation. Average within site, then weight sites equally. A lead day is a 24-hour interval after issue. Day 1 covers leads 0.5–24 h. Day 7 covers 144.5–168 h. Do not use the separately reported next-calendar-day scores.

**a.** In [the score table](data/24h/fig4abc_scores.csv), use `day_1` through `day_7`, `crps_pct`, `lo95` and `hi95`. Draw seven points per method joined by fine lines. Use slender vertical intervals and direct labels at the right. Stagger symbols slightly if they overlap. The intervals are pointwise 95% confidence intervals from 3,999 draws of common 14-day block weights. Chronos-3 Large starts at 8.01% (7.75–8.28) and reaches 10.98% (10.48–11.64). The weekly references are much flatter. Use every observed lead day.

**b.** Same rows, `mae_pct`. Show the median forecast's absolute error across the seven days. The two weekly references nearly coincide. Use distinct strokes. The CRPS confidence limits belong to a alone.

**c.** Use the four `week` rows. Plot mean `width80_pct` horizontally and `coverage80_pct` vertically, with a dashed horizontal reference at 80%. Label the axes “Width (% of mean demand)” and “Coverage (%)”. LightGBM and Chronos-3 have similar mean widths but different coverage. This panel needs no fitted line.

**d.** Use [all 103 quantiles per displayed method](data/24h/fig4d_reliability.csv). Plot `quantile_pct` against `deviation_pp`, with a fine zero reference. Positive means more observations fell below or at the forecast quantile than its stated probability. This diagnostic pools eligible observations over all 336 leads. The coverage summaries in c weight sites equally. Keep the tails. The daily proof requires a vertical range reaching at least −11.4 percentage points.

Retain [all ten univariate methods](data/24h/benchmark.csv) for the adjacent table or supplementary checks, including latest reading, climatology, seasonal autoregression, kernel density and the other Chronos models. No extra context-length sweep. Keep any common-context check outside the main figure.

## Figure 5 · What makes an error large?

    a  CRPS in kW against floor area        b  Normalised CRPS against floor area
    c  Error by target weekday, three service groups and bank holidays
    d  Sites with the lowest CRPS by method and lead day, optional strip

Use the [previous Figure 5](../figure5/NOTES.md) for geometry only. Panels a–c follow the same history-only Chronos-3 Large forecast as Figure 4, over the **first 24 elapsed hours**. Keep the x coordinates identical in a and b. This makes the change in scale visible without changing the sites.

- **a, b · Same 77 sites, two units.** Use the [local building table](../../rolling/private/figure_brief/24h/fig5ab_buildings.csv). Two 81 × 56 mm plots. Use gross internal area in m² on a log x axis, with 62 measured sites and a separate strip for the other 15. Use the same deterministic horizontal offsets in both strips. Plot `crps_kw` in a and `crps_pct` in b. Use log y axes labelled in natural units, with separate tick ranges. Use the service and CHP marks described above. No trend line. In the daily proof the rank correlation with area across the 62 measured sites is +0.885 for kW and −0.217 for normalised CRPS. Large absolute errors and poor relative accuracy are different questions.
- **c · Target weekday.** Use [calendar summaries](data/24h/fig5c_calendar.csv). Retain three aligned facets at 168 × 47 mm overall. Plot each class mean `crps_pct`, Monday to Sunday, with vertical interquartile bars `site_q25` to `site_q75`. Detach the bank-holiday point. Use a common dashed reference at the 77-site first-day mean from 4a. The `all` rows check the overall pattern. For the daily issue, the mean is 9.06% on Tuesdays, 5.28% on Sundays and 11.88% over 11 shared bank holidays. The separate `lo95` and `hi95` columns describe uncertainty in the mean. Keep them for the table or notes, distinct from between-site spread.
- **d · Optional, approximately 168 × 30 mm.** Use [the lowest-score counts](data/24h/fig5d_lowest.csv). Draw seven horizontal or vertical stacks, one per lead day, each summing to 77. Show only methods with nonzero counts and preserve ties. The comparison covers ten meter-only methods. Chronos-3 Large has the lowest observed CRPS at 60 sites on day 1 and 41 on day 7. The median gap between first and second is just 0.037 and 0.076 percentage points respectively. Keep the small gap visible in the proof notes. These counts describe the observed test period. They do not identify a preferred deployment model. Move this strip to a supplemental proof if it crowds c.

Retire the old earlier-width panel. Its comparison period overlaps the revised test. Leave warning thresholds, weather effects, cluster analysis and scenarios for subsequent work.

## Delivery and final data change

1. For Figures 3–5, return a combined in-context PDF, individual colour and greyscale pages at print size, vector panels, editable code and one short check file. Keep captions as measured spaces for the writer. Flag all references that need updating. In the proof copy replace the existing `fig:benchmark` artwork with Figure 4 and insert Figure 5 directly after it. Do not duplicate the original benchmark or silently renumber the live draft.
2. Keep the issue times and lead definition visible in the proof notes. Across all seven lead days the daily comparison covers 399 issues and 9,584,082 eligible forecast errors per method. The six-hourly comparison should cover 1,596 issues and 38,237,341 errors per method. The three refresh schedules share issues. Never add their sample sizes.
3. [Progress by method](../../rolling/fresh_progress.csv) identifies complete reports. A local job is queued to create `data/12h/` and `data/6h/` with the same filenames once all ten corresponding meter-only test reports are ready. The building table has the same cadence folder under `rolling/private/figure_brief/`. Switch all panels of Figures 4 and 5 in one pass. Check `period=test`, `test_start=2025-04-01`, `test_end=2026-05-08` and `refresh_hours=6` on every file. Recheck labels, ranges and interpretations.
4. Use the [score extraction script](../../../../../../code/scripts/hospital_rolling/brief_scores.py) to reproduce the tables for Figures 4 and 5. Keep all hospital-level tables, plot intermediates and raw files on this machine. Send no figure assets or underlying data to S3. Public-facing source tables may contain aggregate values only.

# Figure 3 · Weather forecasts and visitation, first proof

**Start with the [new page beside the original weather page](proof/weather_page_original_vs_figure3.pdf)** (A3, 100 %), then the [new page alone](proof/figure3_page.pdf) and the [working copy](proof/main.pdf). The working copy inserts the new figure as a separate float directly before the current Figure 3. It becomes Figure 3, every later figure moves up by one and the article gains one page. No existing float, panel or caption was changed. The original Fig. 6 stays in the working copy for comparison. The caption is a placeholder 40 mm tall. The active article, the original figure code and the first Figure 1 proof are unchanged.

| Panel | Status | Size (mm) | Content |
|---|---|---|---|
| **a** | From the original Fig. 6 | 86 × 90 | One ensemble median map of air temperature at 2 m, at 12:00 UTC on 1 July 2025. |
| **b** | New | 78 × 90 | Four local forecast traces for the same run, one key. |
| **c** | Moved from the first Fig. 1 proof | 168 × 44 | Daily visits above half-hourly grid demand, 20 May to 2 June 2024. |

The page ends at **c**. The optional **d** is proposed below.

Code: one script per panel ([fig3a_map.py](fig3a_map.py), [fig3b_traces.py](fig3b_traces.py), [fig3c_visits.py](fig3c_visits.py)), shared settings in [_fig3.py](_fig3.py) and [build_proof.py](build_proof.py). Run the builder from the repository root with `.venv/bin/python`. It reuses the draft's `_nature.py` and `_weather.py` read-only. [out/](out/) holds each panel as a print-size PDF, a 600 dpi PNG and the plotted data as CSV.

## a · Regional map

- **Source:** TIGGE archive, ECMWF IFS ensemble, 00 UTC run of 30 June 2025, step +36 h (valid 12:00 UTC on 1 July). Control and 50 perturbed members on the reduced Gaussian grid N640. Files `code/data/external/weather/tigge_maps/2025-06-30_{cf,pf}.grib`.
- **Statistic:** the median across the 51 members at each grid point. This replaces the daily mean of four steps in the original Fig. 6, so the map shows one instant, marked by the dashed line in **b**.
- **Frame and points:**
  - The frame covers England with Wales, the south of Scotland, Ireland's east coast and the near continent, in ETRS89 Lambert azimuthal equal-area as in Fig. 6.
  - The dots are the 48 masked positions of Fig. 2: postcode centroids rounded to 10 km.
  - The open circle (radius 50 km) is a broad locator for the weather grid point of **b**. It is centred on that point rounded to 0.5°, and the code asserts the point lies at least 10 km inside it. No grid-point coordinate is exported.
- **Scale:** filled contours every 2 °C from 12 to 36 °C. The median in the frame ranges from 12.6 to 35.2 °C, so nothing is clipped and the colour bar has no extensions. The scale and units (°C) match the temperature trace in **b**.
- **Greyscale:** the diverging colour map of the draft cannot separate cold from hot in greyscale. The colour bar and the trace in **b** carry the values.

## b · Local ensemble traces

- **Source:** IFS ensemble open data at the same issue (00 UTC on 30 June 2025, 51 members, 0.25° grid), from the site extract `code/data/external/weather/ifs_ens/sites/20250630T00z.parquet`. This is a different product and grid from the TIGGE map. The locator joins them geographically, but map and trace values at the same place are not claimed to be identical.
- **Location rule:**
  - Each of the 77 study sites gets its nearest 0.25° grid point, from the private coordinates, as the extraction does. The grid point serving most sites is used.
  - That point serves **13 sites in 3 trusts**. The 77 sites have **35 distinct weather points**.
  - The 13 sites' traces were asserted identical for temperature, both wind components, precipitation and solar radiation, so one copy per member and step is used.
  - The 48 map positions, 35 weather points and 52 air-quality cells are different geographies.
- **Units, per member and before any summary:**

  | Variable | Derivation | Drawn |
  |---|---|---|
  | Temperature (°C) | K − 273.15 | at valid times |
  | Wind speed (m s⁻¹) | magnitude of (u10, v10) | at valid times |
  | Downward solar irradiance (W m⁻²) | differences of accumulated `ssrd` over consecutive 6-h steps ÷ 21,600 s | over each 6-h interval |
  | Precipitation (mm per 6 h) | differences of accumulated `tp` × 1,000 | over each 6-h interval, from a zero baseline |

  Increments are taken over the whole run before the window is applied. Downward irradiance is not the net short-wave energy of the TIGGE files.
- **Summary:** pointwise median, 25th–75th and 10th–90th percentiles across the 51 members, with one key for all four traces. The shading describes ensemble spread, not verified coverage. The lines are forecasts, not observed weather.
- **Window:** the whole local extract, +0 to +48 h (30 June 00:00 to 2 July 00:00 UTC). The brief allows this for context. With +24 to +48 h alone, temperature and wind would have five points each. The dashed line marks 12:00 UTC on 1 July. The extract ends at +48 h, and no later cycle is spliced in.
- **Precipitation correction:**
  - Five member increments were negative. Each is exactly one or two quanta of the GRIB packing, 2⁻¹⁸ m = 0.0038 mm:
    - −0.0038 mm for members 31, 43 and 48 (interval ending at +24 h) and member 38 (ending at +30 h);
    - −0.0076 mm for member 4 (ending at +48 h).
  - Two of them end after +24 h, worst −0.0076 mm, which matches the brief's "about −0.008 mm".
  - All five were set to zero. The script stops on any value below −0.01 mm.
  - No solar-radiation increment was negative.
  - The list is in [out/fig3b_traces_negative_increments.csv](out/fig3b_traces_negative_increments.csv).
- **Check:** at +36 h the temperature median is **28.94 °C** and the 10th–90th percentiles **27.37–31.29 °C**, as in the brief. The script asserts this.

## c · Daily visits

- **Sample:** the same 15 sites with complete records on every date, 20 May to 2 June 2024. Sources are `activity_fortnight.csv` (daily) and `fortnight_profiles.csv` (half-hourly), from `code/scripts/hospital_profiles/linked.py`.
- **Indexing:**
  - Each series is indexed within each site to its ordinary weekday mean in 2024, then summarised across sites; bands are the interquartile range across sites.
  - Visits use a daily denominator; grid demand uses the site's ordinary weekday mean per half-hour.
  - Footfall leads, as one flat step per date, with no interpolation to half-hours.
- **Calendar:** weekends are shaded light grey and Monday 27 May (the spring bank holiday) darker grey, across both tracks.
- **Temperature is left out**, so that nothing in **c** can be read as part of the 2025 event. The axis says "Date in May and June 2024".
- **Checks:** 15 sites on every date, 27 May the only holiday, visits 110.2 and 77.6 on 20 and 27 May.
- **Wider sample, for the notes:** the [23-site comparison](../../activity.csv) covers 7,856 matched site-days across 11 trusts in 2024. The separate 31-site forecasting exercise includes these 23 sites. Footfall estimates come from mobile phones and can include staff and repeat visits. They observe neither patient arrivals nor simultaneous occupancy.

## Build and page checks

- **Working copy:** the new figure is Fig. 3 on page 6; the original Fig. 6 is on page 11. The article has 23 pages, up from 22. No boxes are overfull and no panel files are missing.
- **Viewed at print size and in greyscale:** [figure3_page.png](proof/figure3_page.png), [figure3_page_grey.png](proof/figure3_page_grey.png) and [the comparison sheet](proof/weather_page_original_vs_figure3.png).
  - Panels **b** and **c** read correctly in greyscale.
  - The map in **a** does not separate cold from hot in greyscale (see above).
- **Spotted on the original page, not changed:** the caption of Fig. 6c says "June 2023 to May 2025", but its axis reads June 2025 to May 2026.

## Departures from the brief

1. **No connecting rule between map and traces.** Under the house rule, the artwork carries no leader lines or call-outs. The locator circle, the side-by-side placement and the dashed line at 12:00 UTC (the map's time) link **a** and **b**. The caption should name both.
2. **Window of b** is 0 to 48 h rather than 24 to 48 h, an alternative the brief allows.
3. **One neutral key for b** (black median, two grey bands) rather than colour per variable. The facet names carry the variable and unit, so the traces stay legible in greyscale.
4. **Placement in the working copy:** a new float numbered 3. The original Fig. 6 and the visits panels of the current Fig. 3 are kept, so the reviewer can compare. The writer decides which old panels to drop.

## Proposal for an optional d (not drawn)

1. **Spatial example, preferred.**
   - Show a target position and its eight nearest sites with observations, as masked 10-km positions, coloured by same or different trust.
   - Use lines whose width encodes the correlation of daily forecast errors at a common issue time, taken from the supplement's kriging set-up. Distances would come from the private coordinates, never the rounded display positions.
   - An alternative is to redraw the existing distance and error-correlation panel (`spatial_dependence.py`) at this page's width.
   - Neither version should suggest that proximity establishes common demand or better forecasts.
2. **Air quality.**
   - Show hourly NO₂ or PM₂.₅ from CAMS for 30 June to 2 July 2025 at the matched cell of one site in the locator area, with the same time axis as **b**.
   - Coverage is 25 May 2024 to 8 May 2026, on 52 cells.
   - Pollen would need its own units and seasonal coverage. At most one inset.

## Credits for the caption or credit line

- **a:** ECMWF ensemble forecasts from the TIGGE archive; boundaries from Natural Earth. The site positions are the masked positions of Fig. 2, whose ONS boundary credit and Crown copyright notice stay with Fig. 2; no ONS boundaries are drawn in a.
- **b:** "Contains ECMWF open data", under CC BY 4.0 (IFS ensemble open data).
- **c:** The Oxford Partnership acknowledgement below. The PDF and PNG metadata of each panel carry its credit.

This product contains data provided by The Oxford Partnership. Other than providing certain data sets, The Oxford Partnership has not been involved in the development of this product and accepts no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor for any advice contained within it or for the use or reliance any reader may give to it.

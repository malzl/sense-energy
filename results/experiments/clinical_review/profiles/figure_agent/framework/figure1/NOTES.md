# Figure 1 · first proof

**Start with the [proof beside the current page](proof/page3_current_vs_proof.pdf).** It shows page 3 of the current article on the left and the proof on the right, on one A3 sheet at 100 %. The [proof page](proof/page3.pdf) and the [full working copy](proof/main.pdf) are also included. The working copy still has 22 pages, Figure 1 is still on page 3, and pdfLaTeX reports no overfull boxes. The caption is a placeholder 41 mm tall, the height of the current caption. About 68 mm remain below the artwork.

The active article, its figures and the original panel code are unchanged.

## Returned files

- **Panel code:** one script per panel, [fig1a_cohort.py](fig1a_cohort.py) to [fig1e_score.py](fig1e_score.py). The shared geometry is in [_fig1.py](_fig1.py). The scripts import the draft's `_nature.py` and `_framework.py` without changing them.
- **Vector panels:** in [out/](out/), each panel as a PDF at print size, a 600 dpi PNG and the plotted data as CSV.
- **Proof:** [build_proof.py](build_proof.py) redraws the panels, makes the working copy, replaces the five panel rows and the caption, compiles and runs the checks. Run it from the repository root with `.venv/bin/python`.

## Layout

| Panel | Size (mm) | Content |
|---|---|---|
| **a** | 81 × 28 | Two-line heading, then one glyph per site in three rows with aligned group labels. |
| **b** | 81 × 28 | One date axis with rows for meter readings (history, estimation, validation, test), daily visits (2024) and the 29 bank holidays analysed. The letters c and d mark the two examples at their dates. |
| **c** | 168 × 54 | Three tracks for 20 May to 2 June 2024: half-hourly imports, daily visits and the day-ahead temperature forecast. Weekends and 27 May are shaded across all tracks. |
| **d** | 168 × 45 | Tuesday 00:00 to Friday 00:00. One black line of observations, the issue rule at 16:30, a light background after issue, and the median and 50 % and 80 % bands for Thursday. |
| **e** | 168 × 31 | The comparison matrix under the history, and one CRPS bar per half-hour directly under Thursday. |

Panels c, d and e share one axis frame: the left edge is 13 mm and the width 151 mm. The CRPS axes therefore cover exactly the Thursday third of d, and the scripts assert this.

## Checks in the code

- **Cohort:** 84 meters, 77 sites, 18 trusts, six regions; groups of 11, 26 and 40.
- **Periods in b:** the period dates match `support.csv`, and there are 22 + 7 bank holidays. The bars stop at the last day of each window, so the gaps after 30 March and 30 May 2025 are kept.
- **Fortnight in c:**
  - 15 sites on every date, and 27 May is the only holiday.
  - Visits are 110.2 and 77.6 on 20 and 27 May, and the daily import index is 87.3 and 71.2.
- **Forecast in d and e:**
  - At 10:30, the observed import is 3.50 kWh, the median 2.21 kWh and the 80 % interval 1.80–2.98 kWh.
  - The largest score that day is 0.955 kWh, at 10:30.
  - 41 of 48 observations lie inside the 80 % interval.

## Departures from the brief

1. **No explanatory text in the artwork.** Our house rule keeps notes, arrows, call-outs and value labels out of the figures and puts explanations in the caption. So the rule "lower CRPS means better forecasts" is not drawn, and the issue time and the 7.5-hour gap have no labels or arrows. In d, the tick labels 16:30 and 00:00 and the change of background show the gap. The only labels in the artwork are the period names in b and the letters c and d.
2. **Group shapes in a.** The brief asks for circles. I kept the group shapes (circle, square, triangle) so that a matches Fig. 2b and 2c, where the same groups have these shapes. Setting `SHAPES = False` in [fig1a_cohort.py](fig1a_cohort.py) gives circles only.
3. **The comparison key is a matrix.**
   - Rows are information sources and columns are forecasts. The three nested forecasts form a staircase: meter history, then bank holidays, then a temperature forecast.
   - After a gap, the two separate comparisons each mark only the information tested, as an open cell. Their other inputs differ from the nested chain: the visits test used LightGBM with readings, calendar and temperature, and the tests using other sites used ridge regressions and the calibration models. Showing those other inputs would need one row per base model, so no column claims them.
   - There are no arrows.
4. **Visible history starts on Tuesday 7 October.** Thursday then takes one third of the axis, about 50 mm.
5. **`weather_gain_kwh` is left out**, because it would compete with the example.
6. **Smaller changes:**
   - The list of sources has left a, because the inventory is now a separate table.
   - The bank-holiday row stays in b; the brief does not mention it.
   - The visits in c are a daily step line with the interquartile range across sites, to match the imports band.

## For the caption and text

The caption needs to state the following.

- **a:** SENSE provides the meter records under restricted access.
- **b:** what the four segments of the readings bar mean, and that c and d mark the examples.
- **c:**
  - The bands are interquartile ranges across the 15 sites, and the dashed line at 100 is the weekday mean.
  - Light grey marks weekends and darker grey the bank holiday.
  - The temperature is the median of the daily mean 2 m forecast from the ECMWF control run, issued the previous day.
  - Visits include staff and repeat visits.
- **d:**
  - The forecast is Chronos-3 Large with meter readings alone.
  - The vertical rule marks the issue at 16:30, and readings after it, on the grey background, were not available.
  - The target day starts 7.5 hours after issue.
- **e:**
  - In the matrix, each column is a forecast, filled cells mark its inputs and open cells mark information tested in separate comparisons. The first column is the forecast in d.
  - The bars give the CRPS for each half-hour, from all 13 levels; lower is better.
  - Name the samples: the main benchmark scores sites equally, and the visits test covers 31 sites in 15 trusts, weighting trusts equally.
- **Acknowledgement:** c uses visit data, so the caption or the figure's credits need The Oxford Partnership acknowledgement. The PDF and PNG of c carry it in their metadata.

Two references in the text still point to the Thursday forecast as Fig. 1c, and it is now Fig. 1d: `main.tex` line 215 and the Fig. 3a caption at line 257.

This product contains data provided by The Oxford Partnership. Other than providing certain data sets, The Oxford Partnership has not been involved in the development of this product and accepts no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor for the use or reliance any reader may give to it.

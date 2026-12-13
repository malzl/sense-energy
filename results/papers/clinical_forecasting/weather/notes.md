# Temperature forecasts and grid imports

Exploratory analysis at one day ahead, 1 June 2025 to 8 May 2026. The two vector panels fit a single row. Each measures 3.5 × 2.8 inches before the 0.02-inch export margin. All score comparisons use Chronos-3 Large with the holiday calendar and up to 32,768 half-hours of meter history.

## Results for the paper

**Imports were higher on both cold and hot forecast days than on nearby dates with the same weekday and more moderate forecasts.** The median increase across sites was 5.7% [4.1, 8.4] on cold days and 4.0% [2.4, 6.7] on hot days. In absolute units the median differences were 37.9 and 9.6 kWh per day. These are separate medians of the relative and absolute changes. Of 75 sites with matches for cold days, 67 had higher imports. Of 76 sites with matches for hot days, 54 had higher imports.

The comparison dates matter. Across the year, the site-weighted mean import was 119%, 97% and 87% of the estimation-period mean on cold, middle and hot days, respectively. Matching locally in time avoids treating summer and winter as interchangeable. Other factors such as site activity and generation remain uncontrolled. Attribute the differences to association with forecast conditions. These data do not establish heating or cooling loads.

**Daily temperature forecasts improved accuracy during sustained cold and hot conditions.** Against typical seasonal temperatures, the reduction in mean scaled CRPS was 0.75 points [0.58, 1.15] during cold spells and 0.78 [0.52, 1.18] during hot spells. Relative to the calendar alone, reductions were 0.81 [0.64, 1.19] and 0.80 [0.56, 1.17]. The inputs change on both sides of the forecast origin.

| Forecast conditions | Sites | Scored site-days | Dates | Observed slots | Calendar | Typical | Daily | Daily minus typical [95% block-weight range] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 77 | 25,206 | 340 | 1,199,016 | 8.49 | 8.45 | 7.95 | −0.50 [−0.60, −0.42] |
| Middle range | 77 | 19,548 | 305 | 930,463 | 8.13 | 8.09 | 7.66 | −0.42 [−0.49, −0.36] |
| Cold | 77 | 1,920 | 40 | 91,715 | 11.27 | 11.23 | 10.42 | −0.81 [−1.05, −0.62] |
| Hot | 77 | 3,738 | 75 | 176,838 | 8.99 | 8.96 | 8.24 | −0.72 [−1.07, −0.45] |
| Cold spells | 76 | 1,223 | 29 | 58,512 | 11.71 | 11.66 | 10.90 | −0.75 [−1.15, −0.58] |
| Hot spells | 77 | 3,164 | 69 | 149,542 | 9.08 | 9.06 | 8.28 | −0.78 [−1.18, −0.52] |

All values use unrounded inputs. Spells are subsets of the corresponding cold and hot days. A date can enter several categories at different sites. [Scores and sensitivities](scores.csv) and [paired differences between temperature groups](interactions.csv) are available.

## Definitions and figure captions

We averaged the 48 day-ahead forecast temperatures for each site and target date. The 10th and 90th percentiles over the preceding two complete years (June 2023 to May 2025, 727 dates excluding clock changes) defined cold days below the lower limit and hot days above the upper limit. Median thresholds were 3.75 °C and 17.89 °C. These are site-relative temperature groups based on daily mean **forecasts**. They carry no official heatwave or warning designation. The daily input is the ECMWF ensemble control initialised at 00:00 UTC on the issue date. The typical input is the pretest mean with a centred 31-day calendar window. We verified all 48 target temperatures against the archived day-ahead series for each eligible case. [Input construction](../../../../code/scripts/hospital_forecast_v2/weather.py) and [thresholds](thresholds.csv).

[Import panel](temperature_imports.pdf) — At each site, match a cold or hot day to the nearest earlier and later middle-range days on the same day of the week, each within 28 days. All three days must be eligible, non-holiday test dates with 48 observed readings. Linearly interpolate the comparison profiles to the target date. For each half-hour, average the observed minus interpolated import within site and scale by that site's estimation-period mean. Lines and shading show the median and interquartile range across sites. The matched sample comprised 1,658 of 1,668 candidate cold site-days (37 dates, 75 sites, 17 trusts) and 2,414 of 3,282 hot site-days (72 dates, 76 sites, 18 trusts). This retrospective comparison uses later observations only for description.

For the daily relative difference, divide the site's mean difference in daily kWh by its mean matched daily kWh and take the median across sites. The 95% ranges resample contributing trusts 3,999 times, retaining their sites and dates together. They describe between-trust uncertainty for the observed weather. Repeating the matching with 14 and 42 days gave cold-day increases of 6.2% and 5.7%, and hot-day increases of 4.8% and 3.5%. [Matched results](matched.csv).

[CRPS panel](temperature_crps.pdf) — Mean change in scaled CRPS with daily temperature forecasts relative to the calendar alone (squares) or the calendar with typical temperatures (circles). Negative values favour daily forecasts. CRPS integrates over the quantile function interpolated between all 13 levels with constant tails. Scores average observed half-hours within site, divide by the site's estimation-period mean import, multiply by 100 and average equally over contributing sites. The ranges use 3,999 draws of independent mean-one exponential weights on the same 25 non-overlapping 14-day calendar blocks for all sites and arms, with the final block shorter. Each draw recomputes within-site ratios. Bars span the 2.5th and 97.5th percentiles.

Positive block weights retain sparse sites. In the ordinary resampling check, only 2,438 and 2,546 draws retained all contributing sites in cold and hot spells. The corresponding daily-minus-typical ranges were [−1.25, −0.65] and [−1.20, −0.43]. For all dates, the ordinary interval was [−0.60, −0.41], slightly different from the plotted weighted interval. Interpret the sparse ranges as sensitivity to the observed blocks. They cannot establish precision across future seasons.

## Spells and robustness

A spell is a run at one site of three or more consecutive target dates in the same tail, using each date's own forecast. The test boundaries and clock-change dates break runs. We assigned weather before screening for readings. Of 199 cold and 535 hot site-level runs, 194 and 519 contributed at least one score. Concurrent runs at neighbouring sites share weather. Only five blocks contained scored cold spells and seven contained hot spells. The largest blocks contributed 64% and 24% of the respective scored slots. Omitting these blocks in turn gave reductions of 1.08 and 0.84 against typical temperatures. [Spell counts](spells.csv).

The full-spell classification is retrospective. Restricting to the third day onward, when three consecutive day-ahead forecasts were already available, gave reductions of 0.72 and 0.83 points. As a seasonal check, we applied the same percentile rule to departures from typical temperatures, using the pretest data for both the seasonal mean and the thresholds. Reductions in those cold and warm runs were both about 0.75 points. This alternate definition includes relatively warm days in cooler months.

## Reproduction

Run the following from the repository root. Only aggregate outputs are written here. The scripts use the saved v2 arrays and [the exact scoring function](../../../../code/scripts/hospital_forecast_v2/score.py). An independent integration of squared cumulative probability errors on 12,241 observed half-hours agreed within 0.000000000001 kWh for each arm.

```bash
.venv/bin/python -B results/papers/clinical_forecasting/weather/temperature.py
.venv/bin/python -B results/papers/clinical_forecasting/weather/temperature_imports.py
.venv/bin/python -B results/papers/clinical_forecasting/weather/temperature_crps.py
```

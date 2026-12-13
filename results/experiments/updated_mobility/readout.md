# What the expanded 2024 SENSE mobility archive shows

26 November 2026. UK NHS venues and university visitor profiles. Errors below are percentages of observed demand or visits, calculated within each venue before averaging venues equally. A percentage-point change compares two methods on exactly the same site-days. Negative changes improve error.

## Findings for the investigator

- For daily venue visits, T0-Gamma on own history and calendar had the lowest error among issue-time methods. It beat ridge with lagged peers on 514 of 614 venues. Chronos-2 with peers was within 0.23 percentage points of T0-Gamma and the paired interval included zero. Shared visit history improved ridge and Timestral on forward dates.
- For hospital electricity, calendar and six weeks of meter history carry most of the usable signal in these tests. Six weeks versus one reduced half-hourly error by 2.37–3.56 percentage points and improved attainable battery peak-cut capture by 7.09–10.24 points. Chronos-2 with six weeks, issued weather and calendar had the highest capture among gate-compatible arms at 45.83%. Adding lagged visits produced no clear battery gain in any family. Timestral's 0.057 pp peak-error improvement was small, and Chronos-2's error worsened by the same amount.
- Cold spells coincided with higher hospital import and peaks. The visit response was uncertain. The primary heatwave result rests on four calendar dates. Same-year forecasts and event associations cannot substitute for an independent year of outcomes.

All 625 NHS visit polygons map to England. The [spatial readout](spatial_readout.md) and [regional map](spatial_patterns.pdf) cover regional footprint, travel profiles, weekend activity, daily co-movement and meter coverage.

## What changed in the source

The delivery contains 225,141 recorded NHS polygon-days across 625 polygons from 1 January to 31 December 2024. It contains 351,315,220 recorded visits. One person may account for several visits, and these counts can include staff and other visitors. They cannot identify admissions, attendance by patients, or clinical demand. There are 523 full-year polygons and 3,609 missing polygon-days. The headerless national file starts with a valid observation. Missing dates were excluded from outcome scoring.

The five original campus visit/profile tables reproduce the previous versions when parsed. The updated file adds NHS visitation and surrounding building and visitor attributes, and profiles for 4,215 university entries. The university ID table has 4,240 entries. The only day-by-day university series remains the original campus series. Detailed LSOA origin weights remain available for only the four original destinations in the separate earlier delivery. A visit-date label from 2024 does not establish that the same data or the 2026 polygon definitions were available operationally in 2024.

For meter matching we joined each registered postcode point strictly inside an NHS polygon, linking the geometry to visit counts by its unique provider ID. Fifty-six site codes hit 51 polygons. Requiring one site per polygon and one polygon per site left 47. Forty-three had at least 120 days for the adjusted daily analysis. Campus size and meter coverage can differ even for a unique spatial match. Each result specifies its analysis population. Two of the three original hospitals had a unique expanded polygon. Their new-to-original visit totals were 1.135 and 0.262, with daily correlations of 0.995 and 0.811. The third had no unique spatial match. A person comparing the original and national analyses must retain the count definition and polygon used in each.

## Visits and estate size

Among 593 venues with at least 330 recorded days, the median venue's daily median was 242.5 visits. The 10th and 90th percentiles of venue medians were 31 and 6,309. The median weekend-to-weekday count ratio was 0.577. The median venue's monthly average relative to its annual average reached 1.52 in December and was 0.82 in November. Restricting to the 523 venues reporting every day gave December 1.517 and November 0.819, ruling out changing venue composition as the sole explanation. These series alone cannot separate movement in visits from changes in the provider's measurement or coverage.

K-means on each venue's seven weekday means divided by its own annual daily mean selected two groups out of 2–6 candidates. At 251 venues Saturday/Sunday averaged 0.53/0.49 of the yearly mean. At the other 342 the figures were 0.74/0.71. The silhouette was 0.254, consistent with a continuum of weekend dependence. Re-estimating two weekday clusters separately for January–June and July–December gave adjusted Rand index 0.583, indicating some stability and substantial membership changes. Separately clustering standardized age, income and visitor-style profiles, plus distance for NHS, selected two groups for NHS (silhouette 0.300) and universities (0.325). Agreement between NHS profile clusters and weekday clusters was close to chance (adjusted Rand index 0.004).

We removed duplicate and conflicting building IDs and used a strict spatial join. The 2,679 uniquely matched NHS buildings spanned 625 polygons. Across 593 polygons with enough visit records and usable building totals, the rank correlations between mean visits and floor area, annual building electricity demand, and annual gas demand were 0.882, 0.877 and 0.873. The latter two fields are provider building-demand estimates. This is a between-venue scale relationship. Day-to-day changes at the same hospital give a different result.

## Forecasts from calendar and past counts

We fit a separate ridge model per venue with fixed penalty 10 and an expanding training window. Each of eight forward test months from May to December uses training labels through two days before its first date. The calendar includes weekday, annual seasonality, holidays and Christmas. Own and peer history uses D−2, D−7 and a seven-day mean ending D−2. National peers exclude the target and each peer is normalized by its January average. D−2 is an availability assumption for archived counts. Same-day-count experiments measure the potential value of contemporaneous information.

| Prediction and added input | Venues | Site-days | Baseline nMAE | Augmented nMAE | Difference, 95% interval (pp) |
|---|---:|---:|---:|---:|---:|
| NHS visits, lagged peers | 614 | 144,229 | 33.665% | 32.903% | −0.762 [−1.383, −0.190] |
| NHS visits, observed same-day peers | 614 | 144,229 | 33.665% | 29.610% | −4.055 [−5.511, −2.699] |
| Mean hospital import, lagged own visits | 43 | 9,011 | 15.072% | 16.069% | +0.997 [+0.199, +1.922] |
| Peak hospital import, lagged own visits | 43 | 9,011 | 17.037% | 17.914% | +0.877 [+0.236, +1.473] |
| Mean import with issued weather, lagged own visits | 43 | 8,971 | 16.044% | 17.187% | +1.143 [+0.213, +2.416] |
| Peak import with issued weather, lagged own visits | 43 | 8,971 | 17.282% | 18.089% | +0.807 [+0.097, +1.487] |

Lagged peers helped 464 of 614 visit forecasts. Seven of eight test months improved. August gave the largest monthly gain. Removing any single month retained a gain of 0.44–0.93 pp. Only nine of 43 hospitals improved their mean-import error with lagged visits, and eight improved peak error. Omitting any one month still left both mean and peak error higher. Even actual target-day visits slightly worsened average import error under this model. Weighting by total observed volume also preserved the pattern. Lagged peers changed pooled visit error from 15.343% to 14.989% (−0.354 pp, interval −0.588 to −0.124). Lagged visits raised pooled hospital mean-import error by 1.590 pp and peak error by 0.962 pp. Intervals use 2,000 synchronized 14-day circular-block resamples across all venues and preserve common dates. Differences between rows with different weather availability or meter preparation cannot isolate the effect of weather itself.

Median raw log-visits/log-import correlation across the 43 hospitals was 0.294. After controlling for month, weekday, heating and cooling degree days, solar exposure, holidays and Christmas, the median elasticity was 0.0043. A 10% increase in visits corresponds to about 0.04% higher daily import at that elasticity. Twenty-seven coefficients were positive and eight passed a nominal 5% check. None survived Benjamini–Hochberg adjustment across the 43 own-visit tests. The median correlation after residualizing both series was 0.010. The median partial R² was 0.0048. That measures the share of residual variance explained after controls. Standard errors allow seven days of autocorrelation.

## Weather events, footfall and import

We used the existing SENSE local gridded retrospective weather. A heatwave requires at least three consecutive days above or equal to the local 25–28°C daily-maximum threshold. A cold spell requires at least two consecutive days with mean temperature at or below 2°C. For every event day we compared that site's outcome with the median of at least two nearby dates on the same weekday with matching holiday status, excluding weather events and their three-day buffers. Candidate controls were within 28 days either side. Effects are geometric mean changes. The same procedure covers the three days before and after an event. Time blocks are resampled jointly across sites. There is a separate nearest-weather analysis for 417 NHS polygons within 25 km of a SENSE weather location.

| Strict meter-match outcome | During cold spell, change [95% interval] | During heatwave, change [95% interval] |
|---|---:|---:|
| Mean import | +6.91% [+1.19, +11.33] | +18.53% [−0.71, +52.34] |
| Peak import | +10.40% [+3.96, +15.60] | +17.48% [+3.50, +29.43] |
| Recorded visits | +6.91% [−12.08, +16.67] | −4.05% [−7.59, +0.42] |

Cold-spell meter evidence comprises 36 sites, 320 site-days and **17 distinct calendar dates**. Mean/peak import were already +2.90%/+4.29% in the three preceding days, and +11.97%/+14.82% in the three following days. Removing doctor-strike dates and the Christmas period from both event observations and controls left cold-spell mean/peak import +7.34%/+11.43%. Requiring fully observed local time windows gave +8.17% [+3.69, +12.03] for mean import from 08:00 to 18:00, and +1.51% [−11.66, +10.30] from midnight to 06:00. The two windows had different coverage and their difference was not directly tested. The changes are compatible with higher winter load; the time ordering and design do not establish causality.

Heatwave meter evidence comprises **six sites, 17 site-days and four dates**. After the strike/Christmas exclusion, the peak estimate became +13.91% [−6.79, +29.43]. In the wider weather-proxy sample, heatwave visits rose 2.84% on average. The two weekday clusters also differed in sign under the proxy analysis. These figures reflect the same four calendar dates. Spatial replication cannot supply independent heat episodes or establish different behavioral responses. The wider cold-spell visit estimate was +4.24% [−14.16, +14.43].

Lowering the local heat threshold by 1°C, the repository's gridded-temperature sensitivity, expanded the meter sample to 17 sites on nine dates. Mean/peak import were +16.5%/+18.6%. Visits in the broader sample fell 3.54% across 209 venues on 15 dates, reversing the broad-sample sign under the original threshold. The direction of the heat–visit result depends on the exposure definition.

The repository also defines high wind (gust ≥22 m/s), heavy rain (≥25 mm/day) and snow (≥5 mm water equivalent/day). Using an event-specific exclusion buffer, the metered peak was +8.60% on high-wind dates (43 sites, 22 dates, interval +0.48 to +12.28%), +0.05% during heavy rain (30 sites, 11 dates, −7.47 to +5.67%) and +11.36% on snow dates (16 sites, five dates, +0.89 to +14.65%). Visits on snow dates were −12.10% (17 venues, five dates). These are exploratory contrasts, with multiple comparisons and overlapping weather types.

The hospital model replay also exposed an input issue. The repository’s offline KNN-filled meter history can use later days, and the filled table omits one scored hospital altogether. That hospital contributes 131 valid issue days in raw meter data. All final half-hourly runs use the raw history within the gate, with all three models evaluated on identical meter observations.

## Which model to use for daily NHS visits

On identical site-days, the best gate-compatible national visit forecast examined was T0-Gamma with local visit history and calendar. Its error was 30.28%, beating ridge with lagged peers (32.90%) by 2.63 pp [1.53, 4.13]. It improved 514 of 614 venues and also lowered volume-weighted error by 1.35 pp [0.54, 2.25]. Lagged peers improved Timestral from 33.66% to 32.53% and improved ridge, whereas T0-Gamma reached 30.38% with them. The T0-Gamma peer-minus-base difference was +0.108 pp [−0.075, +0.315]. Contemporaneous peers lowered its error to 28.06%, an informational diagnostic. The comparisons share one retrospectively examined year; independent-year confirmation requires more dated outcomes.

The 27 November follow-up added Chronos-2 to the original daily visit comparison. On the exact same 144,229 site-days, Chronos-2 scored 30.54% normalized error using own visit history and calendar, and 30.51% with lagged peers. The latter beat ridge with peers by 2.39 percentage points (95% paired 14-day block interval 1.20 to 4.06) across 518 of 614 venues. Compared directly with T0-Gamma on own history, its error was 0.23 points higher (95% interval −0.10 to +0.64); this year does not establish a clear winner between them. Using visit-volume weighting gave 13.62% for Chronos with peers and 13.63% for T0-Gamma on own history. Actual same-day peer counts brought Chronos to 29.44% and serve as a diagnostic.

## Original origin-weighted work

The five earlier aggregate JSON reports reproduced exactly using the repeated inputs and original four-destination LSOA archive. In the original three-hospital post-2024 forecast comparison, adding visit-weighted origin weather to local issued weather increased daily import error by 0.118 pp and peak-size error by 0.114 pp. It reduced the share of attainable battery peak cut from 26.14% to 25.20% (−0.94 pp, 95% interval −1.80 to −0.12). These are different dates and cohorts from the new 2024 national study. Both Timestral foundation-model origin/footfall scorecards also matched the older JSON exactly. In the T0-Gamma replay the daily, footfall, peak-magnitude, half-hourly and battery aggregate percentage scores differed from the older outputs by less than 0.003 pp; peak timing differed by at most 0.002 hours. The current readout uses the rerun values. The narrower origin-weather study did find specific gains. Timestral improved daily error by 0.293 pp versus local-only weather, but its advantage over equal-weight origin weather was only 0.014 pp [−0.071, +0.101 improvement]. T0-Gamma gained 0.131 pp [+0.017, +0.248] over equal-weight origin weather. These comparisons concern fixed annual geographic weights at three hospitals and have a different meaning from observing each venue’s daily visits.

## Foundation models on matched forecast dates

Each family issued seven day-ahead half-hourly hospital forecasts on the same 12,657 site-days at 44 sites. One of the 45 candidate meter files had no eligible days. There are 607,540 scored half-hours per configuration. Local delivery days retain the 46/48/50 half-hours across clock changes. A complete nonnegative target day, corresponding visit observations and at least 168 valid half-hours of recent meter history were required. The D−1 16:30 London issue used raw meter observations available within the issue window, a calendar and local IFS temperature, dew point and wind, with same-clock persistence when an issued weather value was unavailable. The 00 UTC D−1 IFS ensemble supplied complete target-day temperature and wind on 12,153 of 12,657 site-days, and dew point on 11,334. The daily ridge weather check uses the IFS control instead. Earlier repository probes used realized weather as a sensitivity. The six-week baseline uses 2,016 half-hours. The operational mobility arm adds previous-day counts to the historical context. Separate diagnostics supply the actual target-day visits or actual university visits. A second baseline/oracle comparison uses 336 half-hours. No foundation-model parameters were fitted.

Half-hour and daily peak errors are site-normalized percentages. Battery capture is the fraction of total technically attainable peak reduction delivered by an import ceiling planned from the forecast. Power is 20% of trailing fortnight mean import, energy is two hours at that power, and round-trip efficiency is 85%. Storage starts full each day. This measures peak reduction and does not establish financial savings. Coverage is the share of observations in the nominal central 80% interval. The grid score uses all nine deciles.

| Model | Half-hour error, baseline → lagged visits | Difference [95% interval], pp | Peak error, baseline → lagged | Battery capture, baseline → lagged | Baseline coverage |
|---|---:|---:|---:|---:|---:|
| Chronos-2 | 12.342% → 12.412% | +0.069 [+0.038, +0.101] | 14.001% → 14.058% | 45.830% → 45.565% | 75.3% |
| Timestral-209M | 12.895% → 12.875% | -0.020 [-0.044, +0.002] | 14.854% → 14.797% | 40.115% → 40.238% | 83.4% |
| T0-Gamma | 12.336% → 12.331% | -0.005 [-0.035, +0.021] | 13.921% → 13.929% | 44.476% → 44.419% | 81.0% |

Six weeks of meter history versus one week, holding the calendar and issued weather inputs fixed.

| Model | Half-hour error change (pp) | Peak error change (pp) | Battery capture change (pp) |
|---|---:|---:|---:|
| Chronos-2 | -3.56 [-3.96, -3.22] | -3.93 [-4.28, -3.63] | +10.24 [+8.63, +11.66] |
| Timestral-209M | -3.08 [-3.40, -2.80] | -3.77 [-4.07, -3.45] | +7.09 [+5.40, +8.95] |
| T0-Gamma | -2.37 [-2.62, -2.13] | -2.80 [-3.04, -2.57] | +7.35 [+5.93, +8.73] |

Daily NHS visit forecasts used May–December, an 84-day input history ending D−2 for the frozen models and the same test labels as ridge. All four methods below share exactly 614 sites, 144,229 site-days and 245 dates. The same-day peer result uses contemporaneous observations.

| Method | Own history + calendar | Add lagged peers | Difference [95% interval], pp | Same-day peers |
|---|---:|---:|---:|---:|
| Ridge | 33.665% | 32.903% | -0.762 [-1.383, -0.190] | 29.610% |
| Chronos-2 | 30.541% | 30.509% | -0.032 [-0.167, +0.100] | 29.441% |
| Timestral-209M | 33.657% | 32.525% | -1.131 [-1.449, -0.875] | 30.810% |
| T0-Gamma | 30.276% | 30.383% | +0.108 [-0.075, +0.315] | 28.060% |

The complete scorecard also includes peak timing in hours, pinball in kW, normalized quantile-grid CRPS, central 80% coverage, short-context controls and separate heatwave, cold-spell, holiday, strike, unusual-footfall and typical days. Extreme-event subgroup sizes are limited.

| Original three-hospital origin-weather replay | Daily error, local → origin-weighted | Peak error, local → origin-weighted | Battery capture, local → origin-weighted |
|---|---:|---:|---:|
| timestral | 14.22% → 13.92% | 15.66% → 15.80% | 30.95% → 30.19% |
| t0gamma | 12.33% → 12.21% | 14.81% → 14.77% | 33.15% → 33.16% |

[Chronos versus T0-Gamma](national_chronos_vs_t0gamma_scores.csv) · [Matched model-versus-ridge contrasts](national_model_comparison_scores.csv) · [Model comparison figure](model_comparison.pdf) · [Half-hourly scorecard](foundation_electricity_scores.csv) · [Model coverage](model_coverage.json) · [Leave-one-month-out and monthly ridge results](national_visits_monthly.csv) · [One-degree heat threshold sensitivity](event_heat_minus_one_degree.csv) · [Source and cluster checks](source_and_cluster_checks.json)

## Local artifacts

- [Archive coverage](inventory.json), [monthly visitation](monthly_visitation.csv), [behavioral clusters](clusters_weekday.csv), [profile cluster selection](cluster_selection.csv), [building associations](building_associations.csv)
- [National visit scores](national_visits_scores.csv), [electricity scores](electricity_scores.csv), [issued-weather sensitivity](electricity_issued_weather_scores.csv), [elasticities](elasticities.csv)
- [All event stages](event_response.csv), [day versus night](event_time_of_day.csv), [strike and Christmas sensitivity](event_no_strikes_christmas.csv), [weekday clusters and weather](event_weekday_clusters.csv), [high wind](event_high_wind.csv), [heavy rain](event_heavy_rain.csv), [snow](event_snow.csv)
- [Visits and extreme weather figure](visits_and_extremes.pdf), [daily forecast error figure](forward_forecast_errors.pdf), [agent run log](run_log.md)

This product contains data provided by The Oxford Partnership. Other than providing certain data sets, The Oxford Partnership has not been involved in the development of this product and accepts no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor for any advice contained within it or for the use or reliance any reader may give to it.

Issued weather contains ECMWF open data (IFS control forecasts). SENSE electricity meters and weather retain the attribution and use terms of the source checkout.

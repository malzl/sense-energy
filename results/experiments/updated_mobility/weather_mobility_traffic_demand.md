# Do mobility and road traffic improve day-ahead hospital electricity forecasts?

The first matched replay favors meter history, calendar and issued weather over adding hospital visits and nearby strategic-road flow to the same daily ridge model. It tests metered electricity import at hospital campuses in England.

## Main comparison

Twenty hospitals contributed 3,519 complete hospital-days from May–December 2024. Every row below uses the same training and evaluation masks within the experiment. Errors are absolute errors divided by observed demand within each hospital, then averaged equally across hospitals.

| Predictors | Daily energy error | Daily peak error |
|---|---:|---:|
| Meter history and calendar | 17.61% | 19.96% |
| Add issued weather | 17.20% | 19.77% |
| Weather and lagged visits | 19.02% | 20.55% |
| Weather and historical traffic | 17.32% | 19.90% |
| Weather, lagged visits and historical traffic | 18.98% | 20.53% |

Against weather plus meter history and calendar, adding both sources increased daily energy error by 1.78 percentage points [1.15, 2.50] and peak error by 0.77 [0.48, 1.09]. Adding traffic to the weather-and-visits model changed energy error by −0.04 points [−0.17, +0.08]. Intervals resample 14-day blocks jointly across hospitals. [Main comparison](fusion_lagged_visits_scores.csv) · [Increment from traffic](fusion_lagged_visits_traffic_added_scores.csv)

## Forecasting visits before predicting energy

The second experiment feeds the archived T0-Gamma forecast of target-day visits into the demand model. This forecast uses only the venue’s own visit history through D−2 and calendar features. Its archive starts in May, so the downstream monthly model first has enough prior forecast/actual pairs to score July. All arms in this experiment scored the same 2,496 hospital-days across 20 hospitals, July–December. The energy error of the weather baseline was 18.44%. Adding the visit forecast alone gave 18.93%; adding historical traffic alone gave 18.65%; adding both gave 19.14%. The combined-minus-weather differences were +0.70 points [+0.30, +1.06] for daily energy and +0.47 [+0.08, +0.93] for daily peak. The two experiments cover different dates and training histories. [Forecast-visit comparison](fusion_forecast_visits_scores.csv)

## Sources, timing and scope

- Meter observations are raw half-hourly site import. Daily kWh is the sum of interval kWh. Peak kW is twice the maximum interval kWh. Each scored Europe/London day requires all expected half-hours, accounting for clock changes, nonnegative readings and a positive total.
- Local issued weather is the archived 00 UTC D−1 ECMWF IFS control. The features include delivery-day temperature, heating/cooling degree terms and rainfall. At the research issue of 16:30 London D−1, the latest meter and visit features used here refer to D−2. Historical data receipt times are unverified.
- Mobility counts come from the unique site-to-NHS-polygon crosswalk in the expanded SENSE archive. The first experiment uses visits on D−2, D−7 and the weekly average ending D−2.
- Of 43 eligible mobility-linked hospitals, 22 had existing January-quality-screened WebTRIS detector matches, median distance 2.73 km and maximum 4.77 km. Twenty passed the joint data and training requirements. Historical traffic is the log of one plus the median vehicle count on matching weekdays 9–16 weeks earlier, requiring at least four complete-quality days. This measures usual traffic on a nearby strategic road. Neither the road count nor the polygon count identifies people entering the hospital.
- The model is a separate standardized ridge per hospital and outcome, fixed penalty 10, with expanding monthly fits and at least 35 usable training days. The calendar and recent meter history are shared. The design assesses additive predictive value on the matched cohort. Transfer to other roads, hospitals, forecasts with nonlinear interactions, and later periods requires separate evidence.
- Local source files and the existing SENSE loaders cover all inputs. No GPU inference or external download was needed. The reproduction entry point is code/scripts/research_scope/updated_mobility_traffic_demand.py. Traffic source is National Highways WebTRIS. Weather contains ECMWF open data. Electricity is from the SENSE meter archive.
This product contains data provided by The Oxford Partnership. Other than providing certain data sets, The Oxford Partnership has not been involved in the development of this product and accepts no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor for any advice contained within it or for the use or reliance any reader may give to it.

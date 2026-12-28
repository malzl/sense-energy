# Patterns and predictability of grid electricity demand across hospitals and clinics in England

## Abstract

To plan for net zero, hospitals need to know when demand for electric heating could coincide with peaks in electricity imports. We analyse 4.43 million half-hourly observations from 84 meters at 77 clinical sites in 18 National Health Service trusts across six regions of England. The newly available records span December 2022 to May 2026. Eleven acute hospitals account for 72% of mean imports. Daytime imports fall at weekends by a median of 22% at sites with recorded inpatient care and 44% elsewhere. A bank holiday calendar improves forecasts most at sites with the largest weekend reductions. For a pretrained model, the calendar and local temperature forecasts together reduce the mean continuous ranked probability score one day ahead by 7.6% relative to forecasts from meter readings alone. Here, we show that 68% of weekday peaks at acute hospitals occur between 08:00 and noon, a priority period for assessing additional demand.

## Main

*Provisional outline*

- As part of the transition to net zero, National Health Service (NHS) trusts in England need to assess when demand for electric heating could coincide with existing peaks in electricity imports. The Estates Returns Information Collection (ERIC) reports annual electricity consumption at each site. These totals cannot establish when demand peaks.
- Electricity use varies across clinical services. Hospital wards provide care throughout the week, whereas many clinics concentrate appointments on weekdays. At sites that generate electricity, grid imports cover only part of total electricity use.
- The Smart Energy Data Service (SENSE) has made meter records from 25 NHS trusts available for research. We analyse 4.43 million half-hourly observations from 84 meters at 77 clinical sites in 18 of these trusts across six regions of England (Fig. 1).
- We compare daily, weekly and seasonal patterns at 11 acute hospitals, 26 other inpatient sites and 40 other clinical sites. At 23 sites with estimates of visits, we examine how closely electricity imports follow the weekly pattern of visits.
- Previous studies have examined daily and weekly patterns in electricity demand, public holidays and temperature forecasts. We extend comparisons at individual hospitals to assess where a bank holiday calendar and local temperature forecasts improve on forecasts from meter readings alone.
- To forecast daily peaks, we examine how forecast errors vary together across successive half-hours. For trusts with several sites, we also assess how often high imports coincide across sites and how accurately we can forecast the combined peak.

## Results

- **Study design.** Figure 1 shows how we used meter readings, calendar information and temperature forecasts to predict half-hourly imports and daily peaks at individual sites and across sites within a trust.
- **Electricity imports across six regions of England.** Figure 2 locates the 77 sites in England and relates mean power imports to clinical use, floor area and local generation. The 11 acute hospitals accounted for 72% of mean power imports. The daily peak at acute hospitals occurred between 08:00 and noon on 68% of ordinary weekdays. At seven acute hospitals, annual output from combined heat and power units was equivalent to a median of 54% of estimated electricity use in 2025/26. The meters measure the electricity drawn from the grid.
- **Daily and seasonal profiles.** Figures 2 and 3 show how the working week differs across sites. The median reduction in daytime imports at weekends was 22% at inpatient sites and 44% at other clinical sites. At the 23 sites with visit counts, weekend visits fell to 55% of the weekday mean while electricity imports remained at 86%. On weekdays, 70 sites imported more electricity in winter than in summer. In a separate comparison at 31 sites, adding earlier visit counts increased the mean continuous ranked probability score (CRPS) by 0.11 percentage points (Supplementary Results).
- **Forecasts from meter readings.** Figure 4 and Table 1 compare the reference forecasts, statistical models fitted separately to each site, LightGBM and pretrained models. One day ahead, the mean CRPS fell from 13.52% for a weighted mean over eight weeks to 9.58% for LightGBM refitted every 28 days and 8.60% for Chronos-3 Large with meter readings alone.
- **Bank holidays.** Figure 5 relates the value of the calendar to the weekly pattern of imports. Forecasts improved most at sites where imports fell most at weekends. CRPS fell from 12.67% to 7.71% on the seven bank holidays in the main test period, a relative reduction of 39%. Forecasts improved on all seven dates and on 21 of 22 earlier holidays.
- **Cold and hot spells.** Figure 5 compares daily imports with those on nearby dates of the same weekday. At a lead of one day, CRPS for Chronos-3 Large fell from 8.49% with the calendar to 8.45% with typical temperatures and 7.95% with daily temperature forecasts. Together, the calendar and daily temperature forecasts reduced mean CRPS by 0.65 percentage points [0.54, 0.78] or 7.6% relative to meter readings alone. Daily forecasts improved on typical temperatures at 75 sites. The gains were larger during cold and hot spells. Earlier differences in imports on cold days were associated with later gains over the calendar on cold days, with a separate association for hot days.
- **Daily peaks at individual sites.** Table 2 compares forecasts of individual half-hours and peaks. With daily temperature forecasts, the use of earlier errors to construct daily profiles reduced peak CRPS from 17.84% to 13.33% relative to a common quantile level at the same 28 probabilities. Central 80% intervals covered 81.4% of half-hours and 69.9% of peaks on the same days.
- **Simultaneous imports within trusts.** Figure 6 shows how the timing of peaks affects the total. The peak of simultaneous imports averaged 6.2% below the sum of individual peaks. Forecasts of each supply provide a baseline for heat decarbonisation plans. Totals across participating sites describe a different quantity, since sites can have separate grid connections.

## Discussion

*Provisional outline*

- Acute hospitals reached their daily peak between 08:00 and noon on 68% of ordinary weekdays, compared with 46% at other inpatient sites. A single profile for inpatient care would obscure this difference.
- At the 23 sites with estimates of visits, the median reduction at weekends was 45% for visits and 14% for daily electricity imports. Visit counts alone give a limited indication of how much electricity a site continues to draw at weekends.
- The bank holiday calendar improved forecasts most where daytime imports fell most at weekends. Across all test dates, local temperature forecasts improved accuracy more than the calendar did. High imports on cold days gave little indication of the value of temperature forecasts on hot days.
- Forecasts of daily peaks require a separate assessment of uncertainty. On the same days, central 80% prediction intervals covered 81.4% of half-hourly imports and 69.9% of daily peaks.
- The study covered 77 sites with sufficient meter records. The extent to which the findings apply to other hospitals in England remains unknown. A single fortnight accounted for most observations during cold spells.
- For NHS plans to decarbonise heat, the morning peaks at acute hospitals warrant particular attention. Each trust would need to compare projected demand for electric heating with existing imports at each grid connection and account for any loss of local electricity generation.

## Methods

- **Sites and records.** Select clinical sites from the Smart Energy Data Service, link the Estates Returns Information Collection for 2023/24 to 2025/26 and map locations on a 10 km grid. Separate the availability of meter readings from the availability of information on clinical use and floor area.
- **Profiles and visits.** Compare complete weekdays across seasons and distinguish changes in the amount imported from changes in the time of peak imports. Match daily visits and imports on the same dates at each site. A separate forecast comparison omits each of 15 trusts in turn during model estimation.
- **Forecasts.** Use the readings available at 16:30 local time for each of the 48 half-hours on the target date. Compare forecasts 1, 2, 7 and 14 days ahead. Assess additional predictors at a lead of one day.
- **Forecast accuracy.** Integrate CRPS for the distribution obtained by linear interpolation of forecast quantiles with constant tails. Express the mean score as a percentage of mean half-hourly imports during estimation, including for daily peaks. Report paired differences in percentage points. Use coverage and interval width to describe calibration and dispersion.
- **Calendar and temperature.** Compare the same forecasts with and without the bank holiday calendar. Add typical or daily temperatures to the calendar, with both past and future temperatures from the same source. Identify spells from consecutive daily forecasts below the local 10th or above the local 90th percentile.
- **Individual and coincident peaks.** Construct 28 possible profiles from the ranks of previous forecast errors. Sum simultaneous imports before taking the daily maximum. Compare with direct forecasts of the aggregate and examine the contribution of dependence within and across sites.
- **Uncertainty.** Compare forecasts on the same observations. Resample calendar blocks jointly across sites, holiday periods for the holiday comparison and whole trusts for comparisons of site characteristics.

- **Robustness checks.** Vary the timing of meter selection, the latest reading available at issue, site weights, trust inclusion, block length and the number of quantiles. Compare the 48 sites that met the meter criteria in 2023/24 with the 39 that met the criteria in all three years. Bound differences in CRPS for missing imports.

## Supplementary materials

- The section on method details describes the meter and visit records, temperature inputs, statistical models, forecast quantiles and resampling.
- The supplementary results include sensitivity analyses, bounds for missing observations, contributions of predictors to the LightGBM median, and comparisons of dependence within days and across sites.

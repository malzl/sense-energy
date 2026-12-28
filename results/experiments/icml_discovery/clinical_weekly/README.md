# Clinical electricity imports

The source is the restricted SENSE archive. We aggregated 84 import meters to 77 clinical sites in 18 English NHS trusts. The trust analysis sums the sites available to this study. Those totals need not cover the full estate. The analysis estimates distributions of imports and does not infer a physiological, behavioural or equipment response.

## Weekly forecasts

We average within periods in the analysis of power. The source array records energy per half hour, so the script sums consecutive half hours to form one hour of energy. Dividing by the four-week mean gives the same dimensionless ratio for hourly energy or mean power. Each Monday we give Chronos-2 the last 672 hours and request 28 quantiles over 168 hours. All nonnegative marginal readings are kept. Historical ranks use the most recent 28 completed eligible weeks at that site or trust. We require at least 20 weeks and use midpoint quantile positions when there are fewer than 28. Each target must be complete, avoid changes of clock, have positive mean context demand, at least 80% observed history and at least one original reading during the preceding day. Missing past values use the common retrospective panel. The fixed clinical roster predates test evaluation.

Models fit on weeks entirely within June 2024 to May 2025. The final complete test weeks start on Mondays from 2 June 2025 through 27 April 2026. One complete week could not straddle the training or evaluation boundaries. The [site chronology](sites_chronology.csv) and [trust chronology](trusts_chronology.csv) count complete outcomes before and after the donor requirement. Separately, of 3,345 site weeks and 585 trust weeks meeting issue-time criteria with donors, 504 and 195 lacked a complete outcome. These comparisons concern complete records only.

## Daily forecasts

The clinical day-ahead archive uses 28 half-hourly quantile trajectories from Chronos-3 Large, bank holidays and an issued ECMWF temperature forecast. The daily unit is mean import over complete days before the corresponding study year. The test period covers 311 dates from 30 June 2025 through 8 May 2026. The weekly and daily samples overlap. They are separate tests of forecast properties at different resolutions.

Of 22,399 eligible site days with 28 earlier completed profiles, 1,159 lacked a complete outcome. The remaining 21,240 profiles enter the daily test. The donor pool for each forecast includes complete days up to two calendar days before the target.

## Controls

[controls.py](controls.py) selects a single joint competitor and a single direct ramp forecast on the final fifth of earlier dates, then refits on the full eligible history. Additional controls include two static mixtures. The main 20% limit is also tested with energy available for two hours at that power. A transfer experiment excludes every training case in the trust to which the test site belongs. Local historical forecast errors still set the ranks. The alternative coverage analysis requires at least 24 complete target weeks or 120 complete target days per series.

The first daily validation forecast targeted 24 March 2025 and was issued at 16:30 on 23 March. We corrected the split to exclude 73 profiles from 23 March, which were incomplete at issue. The fit used 19,205 profiles through 22 March and validation used 4,362 profiles through 30 May. The [corrected validation scores](nhs_validation.csv) selected the same joint forecast (analogue level ranks) and scalar forecast (neural rank calibration). The final fit used all 23,640 earlier profiles. After the correction, the test CRPS for each control matched the archived value on all 21,240 profiles.

The scripts depend on the source project and its licensed local panels. Use the project environment, a private directory in RUN_CACHE and CPU execution. Run study.py once for sites and once for trusts. The controls additionally require the precomputed daily studies in the preserved directory.

    python study.py sites
    python study.py trusts
    python controls.py sites trusts nhs
    python controls.py --budget sites trusts nhs

The controls files contain absolute differences in CRPS and 95% paired intervals. A negative difference favours the named method. Positive skill is a relative reduction. The suffix budget_controls denotes the additional energy limit.

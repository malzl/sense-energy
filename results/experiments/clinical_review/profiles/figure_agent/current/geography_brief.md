# Figure proof request · Geography and hospital electricity demand

Please propose a standalone figure to follow Figure 2 in the [live article](../../revision/main.pdf). The new Results text is on page 6. Keep the existing six figures and numbering intact until we see your proof. Use the existing article and Fig. 2 visual language. Please return a separate page proof, a greyscale check, the source, numerical checks and a suggested caption written for readers. The paper agent will review the caption and handle integration.

## What should be visible

The northern sites were cooler and drew more power on average. The difference in power changed little at common weather. It shrank when we gave the groups the same mix of clinical services. Within each latitude group the timing of demand still varied widely. Can a reader see both the difference in scale and the similarity of the average daily curves?

Please choose the composition. These are the comparisons I would prioritise, with one optional second proof if it helps. All inputs are in the [aggregate tables](../../geography/). No electricity forecasts enter this figure.

### Where the comparison is possible

Use the [coverage table](../../geography/coverage.csv) and the existing [Figure 1a map code](fig1/fig1a_data.py). The site counts from south to north are 26, 25 and 26. The acute counts are 2, 2 and 7. A small locator with the mix of services beside it may be clearer than repeating the full map. Use the same rounded, separated symbols and boundary credit as Fig. 1a. If needed, obtain the band assignment locally with `paper_geography.panel()[0].band`, matched by site code before rounding. Keep exact positions and codes private. These are thirds of the sample ordered by latitude. Avoid a dividing line across England, coloured regions extrapolating beyond sites or labels suggesting official NHS regions. The middle third includes sites in several regions.

### Power and service mix

Use [north_minus_south.csv](../../geography/north_minus_south.csv), metric `weekday_kw`. Show the signed difference with a zero reference and the full 95% intervals. The small number of trusts is part of the result. If space permits, show both group means too. A separate scale for °C is essential if using `t_mean` (10.64 °C northern, 11.51 °C southern). The values below are checks, not a table for the artwork.

| Stage in file | Southern mean (kW) | Northern mean (kW) | Northern minus southern (kW) | 95% interval |
|---|---:|---:|---:|---:|
| observed | 80.0 | 191.3 | 111.3 | −27.2 to 383.1 |
| common_weather | 82.3 | 192.1 | 109.8 | −31.2 to 382.7 |
| common_service | 113.9 | 128.1 | 14.2 | −72.7 to 119.4 |
| common_weather_service | 118.1 | 128.4 | 10.3 | −79.8 to 118.2 |

Each power value is the mean across sites of their mean power over complete ordinary weekdays. Weather adjustment applies each site's own fitted response to the same daily weather terms. The common service mix uses 11 acute, 26 other inpatient and 40 other clinical sites as weights out of 77. Differences are descriptive. All four other inpatient sites in the northern group belong to one trust.

### Shape within and across latitude groups

Use [profiles.csv](../../geography/profiles.csv). Prefer aligned small multiples for weekdays and weekends with a common vertical scale. Each row gives the across-site distribution for one half-hour, starting at slot 0 for midnight and 47 for 23:30, local time. Each site's ordinary weekday mean equals 100. Weekends use the same denominator. The spread between sites is the point here. The `q25` and `q75` columns describe that spread, whereas `lo95` and `hi95` describe uncertainty in the mean. Show one kind of band. Try the middle half of observed site curves with their median, plus a restrained way to see the other latitude groups. The `common_weather_service` rows only have means and intervals.

If observed and weather-adjusted curves overlap, show the result once. [Variation across the 48 slots](../../geography/variation.csv), rows `group=band`, gives the share of variation between latitude groups. This is 1.07% on weekdays and 2.64% at weekends before weather adjustment and 1.02% and 2.73% afterwards. These figures concern timing relative to each site's usual weekday level. The kW comparison concerns the level itself.

### Distance and simultaneous changes

Use [distance.csv](../../geography/distance.csv) with `common_service=False`. Show mean correlations of daily weekday totals after accounting for the calendar (`calendar`), then also local weather (`weather`). The optional intermediate series `temperature` adds heating and cooling degree days alone. The x-axis has five bins, less than 50, 50–<100, 100–<150, 150–<200 and at least 200 km. Use categories for this axis because the last bin is open. The counts are 134, 154, 128, 211 and 365 pairs. Each pair is in the same service group and different trusts. The near and far means move from 0.173 and 0.184 to 0.081 and 0.072. Use the pointwise intervals. The `air_temperature` rows describe correlations in gridded outdoor temperature. Several sites share a grid point. A separate strip would keep the smaller demand correlations legible.

### Optional seasonal view

For a version more closely aligned with Fig. 2e, [monthly.csv](../../geography/monthly.csv) pairs monthly outdoor temperature with monthly weekday demand relative to the site's weekday mean. These curves require ten complete ordinary weekdays per calendar month pooled across both years. The same 75 sites contribute throughout, with 26, 25 and 24 sites from south to north. Temperature uses all ordinary weekdays for those sites. Use separate aligned axes. Please keep this optional comparison separate from the 77-site estimates.

## Caption and checks

Use June 2023 to May 2025, 37,097 complete weekday and 14,617 complete weekend site-days. Exclude bank holidays and clock changes. The temperature summary uses all 711 eligible dates. The pointwise 95% intervals use 3,999 draws of common weights on trusts, with product weights for pairs. Label means and medians explicitly. Give the direction of every contrast and explain any shading. Include the Copernicus Climate Change Service credit for ERA5. Keep the uncertainty and the coverage limitation visible in the proof. Leave out forecast scores, model names and causal language.

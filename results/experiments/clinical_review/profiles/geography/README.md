# Geography of electricity demand in the clinical panel

[Article, page 6](../revision/main.pdf#page=6) · [Figure 3](../revision/figure3.pdf) · [Supplement, methods on pages 4–5 and results on page 13](../revision/supplements.pdf#page=13) · [Figure brief](../figure_agent/current/geography_brief.md) · [Supplementary Data 4](../revision/supplementary_data_4.csv)

## What differed across England?

The sample has a clear temperature gradient. The 26 northernmost sites averaged 0.87 °C cooler than the 26 southernmost (95% interval across trusts, 0.59–1.10 °C cooler), with 0.58 mm more daily precipitation (0.23–1.00). The difference in grid demand depended strongly on which services the sites provided.

| How weekday power was compared | Southern third (kW) | Northern third (kW) | Northern minus southern (kW) | 95% interval (kW) |
|---|---:|---:|---:|---:|
| Observed | 80.0 | 191.3 | 111.3 | −27.2 to 383.1 |
| Same daily weather terms | 82.3 | 192.1 | 109.8 | −31.2 to 382.7 |
| Same proportions of services | 113.9 | 128.1 | 14.2 | −72.7 to 119.4 |
| Both adjustments | 118.1 | 128.4 | 10.3 | −79.8 to 118.2 |

Use the raw difference to describe this particular mix of sites. The large spread between trusts limits inferences about even its direction elsewhere. Of 26 sites in each outer third, seven in the northern group and two in the southern group were acute hospitals. In the northern group all four other inpatient sites came from a single trust. Removing that trust leaves the standardised difference undefined. The other 17 omissions give −67 to 99 kW. The groups represent the latitude ordering of this panel. The North West contributes 10 sites in two trusts, including five acute hospitals. The East of England contributes 35 sites and no acute hospitals. A direct three-service comparison of those two regions would require extrapolation.

### Usual profiles and simultaneous changes

The three latitude means accounted for 1.07% of variation across normalised weekday curves and 2.64% at weekends. After weather adjustment the shares were 1.02% and 2.73%. Grouping by service instead gave 6.81% and 8.63% on the observed profiles. These are descriptive shares of squared differences within this sample. The groups overlap across classifications, so the shares cannot be added. A grouping with many levels can capture more variation simply by fitting more means.

Morning peaks were 6.4 percentage points more frequent in the northern third. After both adjustments, that difference was 0.4 points (−6.1 to 6.1). The corresponding difference in weekend daytime reductions remained 9.3 points (−1.2 to 18.5). Large differences between sites remain even where the group averages are close.

The second comparison asks whether demand moves together on individual days. After accounting for the day of the week and month within year, the mean correlation of ordinary weekday totals was 0.173 for pairs under 50 km apart and 0.184 for pairs at least 200 km apart. With the local weather terms these fell to 0.081 and 0.072. The adjusted near-minus-far difference was 0.009 (−0.022 to 0.028). The average correlation of local temperature departures was 0.995 and 0.876 respectively. Nearby sites can share a grid cell. Electricity correlations use the complete weekdays common to each pair, ranging from 153 to 506 days. Temperature correlations use all 506 ordinary weekdays.

### Robustness and scope

* With three-hourly CERRA temperature and humidity in place of their ERA5 equivalents, the difference at common weather and service mix was 14 kW. Requiring dates complete at every site left just 60 ordinary weekdays and gave 23 kW. Those dates need not represent all seasons.
* The latitude slope uses all sites. After weather and service adjustment, geometric mean weekday power increased by 5% per degree north (−30 to 92%). In the 62-site subset, the estimate was 22% (−15 to 138%) before adding floor area and CHP, and 7% (−9 to 57%) after adding them. Comparing the same 62 sites separates adjustment from changes in membership.
* The adjusted near-minus-far contrast was 0.007 and 0.018 in the two years starting in June. With 20 December to 5 January excluded it was 0.009. CERRA gave 0.011. The two annual analyses each refit the calendar and weather associations.
* Standardising weather holds the panel's dates and each site's estimated responses fixed. Local temperature, humidity, wind, precipitation and solar energy are daily summaries. Unmeasured local conditions, metering boundaries, changes in on-site generation and service differences within categories can remain. No causal effect or national north–south boundary is estimated.

## Reproduction and tables

From the repository root run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python code/scripts/hospital_profiles/paper_geography.py`. The [analysis](../../../../../code/scripts/hospital_profiles/paper_geography.py) reads local site, estate, location, electricity and weather files. It writes the following aggregates and Supplementary Data 4. It does not change model inputs or any prediction. Weather comes from [ERA5 hourly data](https://doi.org/10.24381/cds.adbb2d47) and the [CERRA time series](https://doi.org/10.24381/b45bba0e). Contains modified Copernicus Climate Change Service information.

| File | Interpretation |
|---|---|
| [coverage.csv](coverage.csv) | Sites, trusts, clinical groups and complete site-days by latitude third. The interval spans June 2023 to May 2025. |
| [bands.csv](bands.csv) | Means, pointwise intervals and available site quartiles. Temperature, wind and humidity are daily means. Solar energy and precipitation are daily totals. The exploratory heating and cooling slopes are changes in weekday energy as a percentage of the site's weekday mean per additional degree day, estimated jointly with the other weather terms and calendar. |
| [profiles.csv](profiles.csv) | Paired weekday and weekend curves, indexed by local half-hour slot. Each site's weekday mean is 100. Quantiles describe sites. Limits describe means. |
| [monthly.csv](monthly.csv) | Seasonal curves in Figure 3b cover 75 sites with at least ten complete ordinary weekdays in every calendar month pooled across years. Outdoor temperature uses all ordinary weekdays. |
| [north_minus_south.csv](north_minus_south.csv) | Mean contrasts between the outer thirds. Service weights reproduce the 11, 26 and 40 sites of each type in the panel. |
| [variation.csv](variation.csv) | Percentage of squared variation between group mean curves. The groups are latitude third, service, region or trust. Use omission ranges to assess sensitivity to individual trusts. |
| [gradients.csv](gradients.csv) | Slopes per degree north with stage-specific controls. Mean power and the winter to summer ratio use log regressions with coefficients converted to relative percentage changes. Remaining slopes use the units of the metric. Rank correlations are unadjusted for the listed between-site controls. The summer support check requires at least 60 complete summer weekdays. |
| [regions.csv](regions.csv) | Geographical context for the North West, Midlands, East of England, and London plus both southern regions. Sparse service cells limit direct comparisons. |
| [distance.csv](distance.csv) | Pairs of the same service type in different trusts, grouped in 50 km bands. The final category starts at 200 km. RMS values are distances between the usual curves, in percentage points of weekday mean. The optional common-service comparison fixes the pair mix to that of all 992 pairs. |
| [near_minus_far.csv](near_minus_far.csv) | Paired differences between the under-50 km and at-least-200 km groups, with the same trust weights applied to both. |

The 3,999 draws use positive exponential weights at trust level, with the product of the two weights for pairs. Dates, fitted weather responses, reference weather and target service shares are fixed. The intervals describe variation with the observed trust composition. No multiple-testing adjustment was made. Do not interpret a wide interval spanning zero as evidence of equivalence.

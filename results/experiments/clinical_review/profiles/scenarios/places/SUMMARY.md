# Hospitals, their neighbours and their neighbourhoods

27 December 2026. Exploration for the report, not for the paper. CPU only. Brackets are 95 % intervals with whole trusts as the unit.
Code: `code/scripts/hospital_places/`. The hypotheses were written down before any deprivation value was joined to a site (`hypotheses.py`).

## Short answer
- **Kriging adds almost nothing.** After type, size, age, CHP and temperature, a neighbour of another trust says very little about a hospital.
- **What looks like geography is mostly the trust.** Kriging without a trust effect finds a clear map of overheating reports and electrical failures. With a trust effect the map of failures is gone in both years, and the map of overheating is gone in 2025/26.
- **Overheating reports follow the trust, not the area.** Other sites of the same trust remove 20 % of the error in both years. Neighbours of other trusts remove none.
- **No link between deprivation and the estate was found.** Hospitals in deprived places show no sign of more energy per m2, more failures or more backlog. The interval for electricity is narrow.
- **A neighbour never warns.** The past readings of 76 other sites do not improve the forecast of a site. Their readings at the same moment help a little (about 3 %).

## 1. Kriging
Model: controls + trust effect + spatial process + site noise, restricted maximum likelihood. Yes/no outcomes: logistic version (Laplace). About 1,700 sites for electricity, 1,500 for heat, 800 for capacity, 2,400 to 2,570 for reports; 174 to 197 trusts. The table shows squared error removed, compared with the controls alone.

| Outcome | Neighbours of other trusts, 2024/25 | 2025/26 | Same trust, 2024/25 | 2025/26 |
|---|---|---|---|---|
| Electricity per m2 | 1.6 [-0.1, 3.3] | 0.5 [-0.3, 1.3] | 4.2 [1.4, 7.7] | 6.4 [2.6, 11.2] |
| Heating fuel per m2 (two trusts removed) | 1.3 [-0.5, 3.0] | 0.1 [-0.9, 1.1] | 3.4 [1.2, 5.8] | 4.4 [0.6, 9.6] |
| Peak as share of capacity | 0.0 [-1.1, 1.1] | -1.9 [-3.2, -0.8] | 1.1 [-0.9, 3.6] | 3.6 [0.9, 7.1] |
| Overheating reported | -4.8 [-11.5, 0.4] | -4.8 [-9.4, -0.9] | 20.1 [11.3, 28.4] | 20.7 [13.5, 27.9] |
| Electrical failure reported | -5.5 [-12.1, -1.1] | -1.4 [-3.2, 0.0] | 3.6 [-4.1, 11.0] | 4.3 [-1.7, 11.0] |

- With 50 km squares left out the gain is also about 1 % or less, except heat in 2024/25: 2.8 [0.0, 5.5]. It is not confirmed in 2025/26: 0.2 [-0.7, 0.9].
- Electricity by CRPS: 1.1 % [0.3, 2.0] in 2024/25, 0.4 % [-0.05, 0.8] in 2025/26. Real or not, it is too small to use.
- The 90 % intervals of the models cover 90 to 93 % of left-out sites. The models are honest, there is just little to find.
- Most of the variation that is left belongs to the single site: 87 % for electricity in 2024/25.
- Usual kriging gives overheating a spatial share of 42 % and 27 %, and failures 39 % and 25 % (all p < 0.01). With a trust effect: 28 % and 2 %, and 0 % and 0 %. The 28 % (p = 0.015) brings no skill at left-out trusts.
- Hot days do not explain the reports well: odds ratio per s.d. of hot days 1.20 [0.91, 1.59] and 1.20 [0.95, 1.52].
- Peak as share of capacity is alike only within about 300 m and only inside a trust (correlation 0.55 and 0.57). That is one campus, not a region.
- No support for a direction (anisotropy) after the final fits.
- **A useful side result: reporting errors.** Two trusts (20 sites) report 5 and 12 times less heating fuel in 2024/25 than in 2025/26. Before their removal they made up most of the trust effect in heat. They should be checked before the heat values of 2024/25 are used.
- **77 metered sites, 18 trusts:** no spatial or trust pattern in the reaction to heat (gain 0.0 %) or cold (0.0 % [-2.5, 1.6]). This sample can only show strong patterns.

### Residual demand in space and time (1 June 2023 to 30 January 2025)
- Residuals of two sites of different trusts correlate by about 0.05 (half-hours) and 0.06 (days). The correlation hardly falls with distance: 0.03 and 0.04 beyond 220 km. The shared part is national.
- Past readings of other sites: 0.0 % [-0.3, 0.4] at 6 hours, 0.2 % [-0.3, 0.8] at 24 hours. Nothing to gain for forecasts.
- Readings at the same moment, when the own meter is late: 3.2 % [1.6, 5.4] at 6 hours; 5.5 % [2.6, 9.6] for daily means one day late. Sites more than 100 km away alone give 2.2 % [1.2, 3.4] and 4.5 % [2.2, 7.1]. This can help to fill gaps, not to forecast.
- Small correlations add up. If all sites count equally, the shared part makes up 80 % [77, 83] of the variance of the daily total. In kWh, large sites dominate and it is 16 % [-2, 29].

## 2. Neighbourhood
Data: Indices of Deprivation 2025, Census 2021, fuel poverty 2024 for all 33,755 LSOAs. Exposure: deprivation score within 5 km. One standard deviation is 8.6 points; the most and least deprived fifths of sites differ by 2.8 standard deviations.

**The own small area is a poor stand-in for the surroundings.** Only 34 % of sites fall in the same national fifth with both. Acute hospitals: own area 2.8 points less deprived than 5 km around [1.4, 4.1]. Other clinical sites: 3.9 points more deprived [2.8, 5.0]. Area-to-point kriging works here: it removes 36 % (urban) and 58 % (rural) of the error of the nearest area, with 91 % and 96 % coverage. The value at the hospital has an s.d. of 9 points, the 5 km mean 3 points.

| Per s.d. of deprivation | 2024/25 | 2025/26 | Within a trust, 2024/25 |
|---|---|---|---|
| H1 electricity per m2 (%) | 0.2 [-3.0, 3.5] | -0.5 [-3.7, 2.8] | -1.3 [-5.0, 2.6] |
| H2 heating fuel per m2 (%) | 2.0 [-2.0, 6.1] | 0.6 [-3.0, 4.4] | 1.7 [-3.0, 6.7] |
| H3 overheating reported (odds ratio) | 1.08 [0.81, 1.45] | 0.92 [0.71, 1.19] | 1.16 [0.76, 1.76] |
| H4 backlog per m2 (%) | -2.0 [-11.6, 8.6] | -7.0 [-17.5, 4.8] | 4.7 [-6.8, 17.6] |
| H5 electrical failure (odds ratio) | 1.01 [0.62, 1.64] | 0.97 [0.68, 1.40] | 1.23 [0.76, 2.01] |
| H6 peak as share of capacity (%) | -2.5 [-7.1, 2.4] | 0.2 [-5.2, 6.0] | -3.3 [-8.9, 2.7] |

- H7, H8 (77 sites): heat 0.16 [-0.39, 0.72], cold -0.37 [-1.18, 0.45] points per deg C. Only differences above 0.8 and 1.1 points would be found with 80 % probability. This is no evidence of "no difference".
- H9, hot days: the opposite of the hypothesis. ERA5 shows 1.3 fewer days above 25 deg C per summer [0.8, 1.7] (Holm p < 0.001), in each of three summers. Distance to the coast explains about a third. Station readings at 171 sites have the same sign but do not confirm it: 0.9 fewer [-0.3, 2.1]. ERA5 cannot see the heat of a city, so this is not a statement on heat risk.
- Holm correction: H1 to H8 all p = 1. Other checks (acute sites alone, own area, 2 and 10 km, kriged deprivation) give no result that holds in both years.
- 36 further pairs (age, health, fuel poverty, heating, overcrowding, density): none passes a false discovery rate of 10 %. Closest is density (q = 0.11): denser places use more electricity (5.5 % [1.5, 9.8]) and less heating fuel (-6.2 % [-10.2, -2.0]). In 2025/26: 2.9 % [-0.9, 6.9] and -4.6 % [-9.5, 0.5]. A lead, not a finding.

## What is interesting
1. Overheating reports follow the trust, in both years. A national map of these reports is a map of reporting practice. Practice and real differences between trust estates cannot be told apart here.
2. No sign of an energy penalty for hospitals in deprived places. For the most against the least deprived fifth, the interval for electricity is about -8 % to +10 %.
3. The shared shock is national and simultaneous. Pooling sites can fill gaps but does not give a warning.

## What is not
Kriged maps of energy use, spare capacity, failures and of the reaction to weather. Deprivation as an explanation of estate performance.

## Limits
- 2025/26 covers the same buildings as 2024/25. It confirms the return, not new hospitals.
- Choices made after first results: lower limit of the spatial range moved from 3 to 0.3 km (the gain for electricity in 2025/26 fell from 0.9 % to 0.4 % CRPS), removal of the two trusts, checks for H9 and hot days, acute sites alone. The left-out scores for heat with all trusts and for yes/no outcomes keep the 3 km limit; no fit came near it.
- Yes/no models with a trust effect predict too many events for an unknown trust (11 to 14 % against 7 to 9 % for overheating). They are compared with a plain logistic model. This explains part of the negative values for neighbours; the ranking of sites (AUC) hardly changes either (0.854 to 0.865 and 0.835 to 0.835).
- Electrical failures: only 65 and 85 sites. "Power failure" is a category only in 2025/26.
- Surroundings are circles, not catchments. Linear effects only. Fuel poverty is modelled by the publisher.

## Figures (`figures/`) and captions
1. `kriging_neighbours`, `kriging_trust`. **The trust tells more about a hospital than its neighbours.** Squared error removed beyond site type, size, age, CHP and temperature, in ERIC 2024/25 (open) and 2025/26 (filled). Left, whole trusts are left out and predicted from sites of other trusts. Right, single sites are left out and predicted from other sites of their trust. Lines, 95 % intervals from resampled trusts. Heating fuel without two trusts with implausible returns.
2. `residual_distance`, `residual_gain`. **Hospitals share a small national shock, and no site shows it first.** Left, correlation of demand after calendar and realised temperature between sites of different trusts, by distance. Right, error removed at a site when the readings of the other 76 sites are added, up to its own last reading (grey) or at the same moment (blue); September 2024 to January 2025. Bands, 95 % intervals.
3. `map_heat_2024_25`, `map_heat_2025_26`, `map_heat_key`. **Heating fuel per floor area after controls and trust effect.** Kriged difference from the expected value in two years. The maps look alike because the buildings are the same. The pattern does not improve predictions at left-out trusts, and no place differs clearly from zero.
4. `deprivation_percent`, `deprivation_odds`. **No sign that hospitals in deprived places perform worse.** Difference per standard deviation of the deprivation score within 5 km, after building controls and region. Grey, comparison of sites within a trust. Lines, 95 % intervals from the delete-one-trust jackknife.
5. `surroundings_deprivation`. **The own small area misleads.** Mean Index of Multiple Deprivation 2025 score of the area of the site and within 2, 5 and 10 km, by site type. Dashed line, mean of England. Lines, 95 % intervals from resampled trusts.

## Files
Tables here: `kriging_skill`, `kriging_variance`, `kriging_skill_distance`, `pairs_by_distance`, `electricity_density`, `reaction_*`, `residual_*`, `deprivation_tests`, `neighbourhood_explore`, `heat_hazard`, `overheating_and_hot_days`, `own_area_and_surroundings`, `area_to_point_check`, `surface_*` (10 km grid).
Site level, private: `../private/places_*.parquet`. Downloads with source, date and licence: `code/data/external/{iod2025,census2021_lsoa,fuel_poverty_lsoa,lsoa21_places}/README.md`.

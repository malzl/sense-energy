# Clusters of NHS sites and trusts in ERIC and KH03

27 December 2026. Exploration for the report, not for the paper. Code: `code/scripts/hospital_clusters/`.
All intervals are 95% confidence intervals (95% CI) from resampled trusts or from standard errors clustered on trusts.

## Short answer

1. There is one real grouping of sites, and it is simple: sites without inpatients, small sites with inpatients, and large hospitals. Inside acute hospitals, inside clinics and among acute trusts we found no groups that beat data without groups.
2. This grouping shows an error in the official site type. About one in four sites of an inpatient type reports no single rooms and no inpatient meals. These sites use energy like clinics, and the meters confirm it.
3. The clusters do not explain the response to heat or cold, or the forecast error.
4. Two results are more useful than the clusters. Newer buildings use more electricity and slightly less heat. Whether a site reports overheating follows its trust, not its weather or its buildings.

## What was done

- Data: raw ERIC returns 2025/26 and 2024/25 (all columns read), KH03 beds by quarter, 77 metered sites.
- Sites: clinical sites with a floor area, without administration and stores: 2,413 sites of 195 trusts (2025/26). Clustering uses the 1,926 sites with at most 20% missing values.
- Variables: 44 ratios, shares and indicators on space, age, condition, tenure, cost, rooms, meals, laundry, waste, water, cleaning and parking. Floor area enters once. Energy variables and all outcomes are left out of the clustering.
- Five variables were removed because many trusts spread one total, or one standard ceiling height, over all their sites: heated volume, management cost, medical equipment cost, other soft FM cost and grounds cost. The same ratio appears at three or more sites of one trust for 45% (heated volume), 37%, 20%, 11% and 10% of sites. They describe book-keeping, not buildings.
- Methods: k-means on the leading components, Gaussian mixture, Ward, HDBSCAN.
- Test: 100 simulated data sets with the same margins, the same correlations between and within trusts and the same trust sizes, but no groups.
- Rule: a solution counts if its prediction strength (learned in half of the trusts, checked in the other half) is at least 0.8 and above the simulated range in both years.

## Do clusters exist?

| Sites | Clusters | Prediction strength 2025/26 (range without clusters) | 2024/25 (range) | Counts |
|---|---|---|---|---|
| All clinical | 2 | 0.97 (0.85 to 0.95) | 0.97 (0.84 to 0.95) | yes |
| All clinical | 3 | 0.81 (0.52 to 0.76) | 0.88 (0.48 to 0.78) | yes |
| All clinical | 4 | 0.90 (0.54 to 0.77) | 0.76 (0.53 to 0.77) | no |
| Acute | 2 | 0.66 (0.58 to 0.81) | 0.68 (0.56 to 0.82) | no |
| Other inpatient | 2 | 0.90 (0.75 to 0.90) | 0.90 (0.69 to 0.88) | borderline, confirmed by meters |
| Other clinical | 2 | 0.73 (0.56 to 0.81) | 0.72 (0.53 to 0.77) | no |

- The three national clusters hold 1,106, 528 and 292 sites. Methods agree (adjusted Rand index with Ward 0.91, with the mixture 0.80). Years agree (0.92, 95% CI 0.90 to 0.94). Agreement with the nine official types is only 0.53.
- The grouping depends on inpatients. Without the variables on rooms, meals, laundry, catering and porters, the three groups are gone (agreement 0.25, prediction strength 0.57). All other differences between sites are gradual.
- Within groups, the data are not normally distributed (silhouette and mixture beat the simulated data). But the groups do not come back in other trusts.
- Trusts with KH03 and ERIC (183 trusts, 65 variables): two clusters, prediction strength 0.99 (range 0.67 to 0.94). They are acute trusts and mental health or community trusts, which the trust type already says. With beds alone, a third cluster of 15 trusts appears, mostly specialist trusts, also a known type.
- Acute trusts alone (134): no clusters. Prediction strength for two groups is 0.66 (range 0.52 to 0.72) in 2025/26 and 0.71 (0.52 to 0.71) in 2024/25, below 0.8 both times, and one mixture component fits best. With beds alone, 13 trusts split off, 12 of them specialist trusts.

## What do clusters add to the official type?

Share of variance (or deviance) explained in trusts left out, 2025/26. In brackets the change against type and floor area.

| Outcome | Type and area | + three clusters | + clusters inside groups | + components as numbers |
|---|---|---|---|---|
| Electricity per m2 | 25% | 27% (+2.0, 95% CI 0.8 to 3.3) | 32% (+6.6, 3.9 to 9.0) | 43% (+17.6, 13.6 to 21.7) |
| Heat per m2 | 11% | 14% (+3.2, 1.3 to 5.3) | 16% (+4.8, 2.5 to 7.2) | 20% (+9.3, 6.0 to 12.7) |
| Overheating reported | 30% | 30% (+0.1, -0.6 to 0.9) | 30% (+0.3, -1.1 to 1.7) | 30% (+0.3, -1.7 to 2.0) |
| Electrical failure reported | 20% | 22% (+1.9, 0.4 to 3.7) | 20% (0.0, -1.6 to 1.4) | 20% (+0.1, -2.5 to 2.6) |

- The same variables used as numbers explain far more than clusters. Cutting the estate into groups loses information.
- Part of the gain from the components comes from the shared floor area. Without variables that are divided by floor area it falls from 17.6 to 7.1 points (4.8 to 9.2) for electricity.
- The 2024/25 returns give the same order, with smaller gains (electricity +1.2, +4.3 and +14.8 points). The gain for electrical failures turns around in 2024/25 (-0.6, -1.0 to -0.3), so it is not a finding.

Metered sites (57 sites of 16 trusts in the national solution, one trust left out at a time):

| Outcome | Three groups of the paper | Three clusters | Change in points (95% CI) |
|---|---|---|---|
| Weekend demand | 10% | 45% | +34.5 (15.8 to 50.9) |
| Night demand | -1% | 6% | +6.5 (-11.9 to 17.0) |
| Response above 16 deg C | 25% | 19% | -6.2 (-23.5 to 3.8) |
| Response below 12 deg C | -3% | 1% | +4.1 (-8.0 to 11.4) |
| Seven-day CRPS, Chronos-3 Large | 7% | 6% | -0.9 (-7.8 to 6.6) |

## What is interesting

### 1. One in four "inpatient" sites has no inpatients

- 28% (21 to 35) of the 877 sites of community, mental health and other inpatient types report no single rooms and no inpatient meals. In 2024/25 it is 26% (19 to 32), and 98% of sites give the same answer in both years. Among mental health sites it is 37% (28 to 45).
- The ERIC definitions place mental health services and community hospitals without inpatient facilities under "non inpatient". So these types look misreported.
- Sites with inpatients use 37% (24 to 52) more electricity and 73% (56 to 91) more heat per m2 than those without, at equal size and region. In 2024/25: 30% (12 to 51) and 69% (46 to 95). Clinics differ little from the sites without inpatients (electricity +11%, 0 to 22; heat +6%, -5 to 18).
- Meters confirm it. Six of the 24 metered "other inpatient" sites with a return have no rooms and meals. Their weekend demand is 58% of a weekday, against 92% at the other 18 (difference -34 points, -40 to -28). The two groups do not overlap (at most 68% against at least 78%). Night demand is 27 points lower (14 to 50).
- For the paper: the group "other inpatient" (26 sites) mixes two kinds of demand profile. Without the six sites, its mean weekend demand is 91% instead of 83%, and its response above 16 deg C is 0.8% instead of 1.1% per deg C. Its CRPS hardly changes (9.0% instead of 9.1%).
- Limit: only six metered sites from four trusts.

### 2. Newer buildings use more electricity and slightly less heat

- Per decade newer, electricity per m2 is 7.5% (6.3 to 8.7) higher and heat 1.5% (0.2 to 2.7) lower. Type, size, region, meals and CHP are held fixed.
- Between sites of one trust: electricity +6.4% (5.3 to 7.5), heat -2.2% (-3.4 to -1.0). Other years: electricity +6.7% (2024/25) and +7.2% (2023/24, fewer controls), heat -2.4% and -2.6%.
- Electricity rises in all three groups. It stays with tenure or activity (water, waste, cleaning staff) held fixed, and at sites that heat with fuel and have no heat pump (+6.3%, 5.0 to 7.7). So electric heating is not the main reason.
- Electricity and heat together do not fall: +1.3% (0.3 to 2.2) per decade in 2025/26, +0.9% (-0.1 to 2.0) in 2024/25.
- Clinics built since 2005 use 60% (42 to 79) more electricity per m2 than the average clinic.
- The heat result is weaker. It has no steady trend over the building periods, and within single groups it changes between years. For acute hospitals alone the heat interval includes zero in both years. Their electricity result is less certain in 2024/25 (+3.9%, -0.9 to 8.9; between sites of one trust +5.2%, 1.6 to 8.9).
- Limit: this is a comparison between sites. ERIC does not say what the newer buildings do differently (ventilation, cooling, equipment). At the 59 metered sites with a building year, age is not related to the response to heat (rank correlation -0.02, -0.24 to 0.25).

### 3. Overheating reports follow the trust

- Among 941 sites with wards, 19% (15 to 23) report overheating. 44% (36 to 53) of the variance that type, size, meals and building year leave open lies between trusts. Chance gives at most 5%. In 2024/25 it is 43% (35 to 53).
- A report correlates with reports at the other sites of the same trust (0.50, 0.43 to 0.57), not with the nearest sites of other trusts (-0.03, -0.07 to 0.02).
- The effect of the weather is not clear: +3.4 points (-0.3 to 7.0) per ten more days above 25 deg C.
- The age of the buildings is not the reason: it is no more alike within trusts than chance (1%, -5 to 6).
- In half of the trusts with three or more such sites, no site reports overheating (53% in 2025/26, 64% in 2024/25).
- Reports do not go with the measured response to heat at 35 metered sites (rank correlation -0.03, -0.37 to 0.30).
- Meaning: the ERIC count is defined through the heatwave plan of the trust, so it mostly measures how a trust reports. It should not be used to rank sites by heat risk.
- Reported electrical failures behave the same way (28%, 16 to 39, between trusts). Electricity per m2 also has a trust component, but a small one (13%, 8 to 17).

## What is not interesting or did not work

- Clusters inside acute hospitals, inside clinics and among acute trusts: not better than data without clusters.
- Clusters against heat response, cold response and CRPS: no gain.
- Occupied beds (KH03) and electricity in acute trusts: no stable relation. Per 10 points of occupancy +6.6% (-1.2 to 15.0) in 2025/26, -0.4% (-4.7 to 4.1) in 2024/25. For the change between the two years +0.1% (-0.9 to 1.2).
- No ERIC variable explains overheating reports beyond type and size. Boosted trees with all variables are worse than type and size (-7.7 points, -11.1 to -4.2).

## Limits

- ERIC is reported by the trusts. Zeros can mean "none" or "not reported". Sites that a landlord services report no energy, water or waste, and many of them are left out of the clustering.
- The years are not independent: the same sites report similar values. The comparisons within trusts and the meters are the stronger checks.
- Sector and specialty shares of KH03 end in June 2024. Beds and occupancy are for the financial year of the return.
- 100 simulated data sets give no p-value below 0.01. Several numbers of clusters and groups were tested, without a correction.
- 18 of the 77 metered sites have no usable match in the return.

## Figures (`figures/`) and suggested captions

**cluster_evidence.** Clusters of NHS sites and the number of groups that other trusts confirm. Clusters are learned in half of the trusts and checked in the other half. A prediction strength of 1 means that all pairs of sites stay together, 0.8 is the usual threshold. Grey areas show the 95% range of 100 simulated data sets with the same distributions and correlations but no clusters (2025/26). Two and three clusters of all clinical sites hold in both years. Within acute and other clinical sites the values lie in the range without clusters.

**sites_without_beds.** Sites of inpatient types with and without inpatients. Left, mean weekend demand of the metered sites as a share of the demand on working days, June 2023 to January 2025. Centre and right, electricity and heat per floor area at all sites in England in 2025/26. "No beds" means that the site reports no single rooms and no inpatient meals. Diamonds show means (geometric means in the centre and on the right), bars 95% CIs from resampled trusts. Sites without beds have the working week and the energy use of clinics.

**building_age.** Electricity and heat per floor area by building year. Points show the difference from the mean of the group in 2025/26, with site type, size, region, meals and CHP held fixed, bars 95% CIs clustered on trusts. Building year is the mean weighted by floor area. Electricity per m2 rises with newer buildings in all three groups, while heat shows no steady trend.

**trust_reports.** What sites share with their trust and with their neighbours. Points show the correlation of a site with the mean of the other sites of its trust and with the mean of the nearest sites of other trusts, after site type, size, meals and building year (the last row without building year). Bars show 95% CIs clustered on trusts. Reports of overheating follow the trust and not the area, although the buildings of a trust are not alike in age.

## Tables

`existence.csv`, `existence_null.csv`, `stability.csv`, `national_clusters.csv`, `explained.csv`, `metered.csv`, `hypotheses.csv`, `trust_existence.csv`. Site and trust values are only in `../private/clusters_*.parquet`.

# Where NHS visit patterns differ across England

All 625 NHS visit polygons in the expanded delivery fall within England’s seven NHS regions. The daily NHS results describe the covered English venues in 2024. Scotland, Wales and Northern Ireland have no NHS visit polygons in this delivery. [Regional map](spatial_patterns.pdf)

| NHS region | All venues | Venues with ≥330 days | Unique meter matches | Median venue’s daily median visits | Weekend visits as % of weekday visits |
|---|---:|---:|---:|---:|---:|
| London | 63 | 62 | 4 | 610 | 63.8% |
| Midlands | 106 | 100 | 12 | 309 | 59.9% |
| North East and Yorkshire | 100 | 96 | 5 | 199 | 57.5% |
| East of England | 79 | 74 | 12 | 204 | 56.7% |
| South West | 103 | 94 | 4 | 117 | 56.7% |
| South East | 114 | 113 | 1 | 266 | 55.8% |
| North West | 60 | 54 | 9 | 469 | 55.7% |

Each qualifying venue counts equally in the last two columns. Restricting to the 523 venues reporting all 366 days gives a similar weekend contrast between London (65.0%) and the North West (56.0%). Facility size, function and visitor mix can differ by region. These are descriptive comparisons. The 47 unique meter matches precede the outcome-specific electricity eligibility filters. The South East has just one unique match despite contributing the most visit polygons. [Regional data](spatial_regions.csv)

## Which patterns are shared by neighbors?

- **Travel distance.** The median venue’s share in the four shortest provider travel-distance bands was 24.2% in London and 37.1% in the South West. Neighboring venues tended to have similar shares even after removing their regional averages. With eight nearest neighbors, Moran’s I was 0.067, with one-sided permutation p = 0.001. The association also appeared with four and sixteen neighbors.
- **Weekend activity.** Regional differences coexist with substantial variation within regions. The eight-neighbor Moran’s I for the weekend/weekday ratio was −0.009 (one-sided p = 0.650). None of the three neighborhood sizes provided evidence of positive local clustering. The two previously reported weekend-behavior groups should not be interpreted as geographic zones. [Neighborhood tests](spatial_neighbors.csv)
- **Daily movements.** After removing each venue’s usual log count for its calendar month and weekday and subtracting the common daily median residual, the median pairwise correlation was 0.025 for pairs within 10 km (1,059 pairs) and 0.014 for pairs at least 250 km apart (55,689 pairs). Nearby venues shared little residual day-to-day movement on this measure. Pair counts share venues and dates. The result does not test whether selected local peers can improve a forward forecast. [Distance-band comparisons](spatial_comovement.csv)

## Methods and scope

A representative point inside each provider polygon was assigned to the repository’s 2024 NHS region boundaries. Distances are great-circle distances between representative points. Each venue has equal weight in regional medians. Moran’s I uses directed, equal-weight nearest neighbors among the 593 venues with ≥330 observed days. For regional adjustment we removed the region mean and shuffled residuals within region. The one-sided p-values use 999 permutations, seed 20261127, and are exploratory across outcomes and neighbor counts. Correlations require at least 250 shared dates. The geographic analysis measures destination patterns. Detailed origin-to-destination records remain limited to the four original destinations.

This product contains data provided by The Oxford Partnership. Other than providing certain data sets, The Oxford Partnership has not been involved in the development of this product and accepts no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor for any advice contained within it or for the use or reliance any reader may give to it.

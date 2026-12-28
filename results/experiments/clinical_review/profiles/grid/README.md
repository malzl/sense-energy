# Observed hospital imports and GB grid peaks

The combined hospital peak fell within an hour of the national peak on **9 of 340 days**. The highest half-hours matched exactly once. At the national peak the hospitals still drew **75.3%** of their combined daily maximum on average. This fraction rose from 70.5% in summer to 80.1% in winter.

| Hospital series | Support | Median peak, local | Within ±1 h of GB peak | Import at GB peak as % of own daily maximum |
| --- | --- | --- | ---: | ---: |
| Individual sites, equal weights | 77 sites, 23,553 site-days | 11:00 | 7.26% | 65.4% |
| Acute | 11 sites, 3,371 site-days | 10:30 | 6.68% | 69.4% |
| All non-acute | 66 sites, 20,182 site-days | 11:00 | 7.35% | 64.7% |
| Daily sum of complete sites | 54–77 sites, 340 dates | 10:30 | 2.65% | 75.3% |
| Same 30 sites throughout | 340 dates | 10:30 | 0.29% | 79.1% |
| Same 30 sites on common dates | 305 dates | 10:30 | 0.33% | 79.5% |
| Same 45 sites on common dates | 305 dates | 10:30 | 0.66% | 73.4% |

The GB median was 18:30. Summer and winter medians were 19:30 and 17:30, compared with 11:00 and 10:30 for the daily hospital sum. Replacing GB demand with NESO England and Wales demand gave 2.35% within an hour and 75.1% of the daily maximum.

## High-demand half-hours

Across sites, an average **20.2% of the highest 5% of GB half-hours** were also in the site's own top 5%. At the 1% threshold the overlap was 9.4%. These rankings pool the same observed dates within each site, so they capture season and day type as well as time of day. The two fixed groups on the same 305 dates gave 25.7% and 15.6% overlap at 5%, and 12.3% and 1.4% at 1%, respectively. The 1% overlaps involved just two dates and one date. The exact overlap depends on which sites contribute.

## Measurement

- The observation window ran from 1 June 2025 to 8 May 2026. [NESO historic demand](https://www.neso.energy/data-portal/historic-demand-data/historic_demand_data_2026) reports National Demand (ND) in MW for Great Britain, excluding station load, pumped storage pumping and interconnector exports. National demand cannot establish local network stress. On-site generation can change metered imports independently of total hospital electricity use.
- [Elexon settlement periods](https://www.elexon.co.uk/bsc/settlement/) start at UK local midnight. We converted midnight to UTC and added 30 minutes per elapsed period. We checked the full sequence including 50 periods on 26 October and 46 on 29 March, excluded those two dates, then matched all 16,320 half-hour starts to both UTC and UK wall time in the hospital panel. We divided measured half-hour kWh by 500 to obtain mean MW. All 48 quality-screened readings were required per site-day.
- For site statistics each contributing site receives equal weight and each of its complete dates receives equal weight within site. The daily sum combines every eligible site that day (median 71), weighting dates equally. The larger fixed group includes sites complete on at least 98% of dates and uses only jointly complete dates. For high-demand overlap we used individual sites and fixed groups to keep membership stable.
- Peak times refer to the half-hour start. Differences of up to 60 minutes count, including exactly 60. Tied peaks share weight equally. Daily percentages are averaged after dividing by each series' own daily maximum. The highest 5% or 1% of intervals receive the exact target weight, splitting boundary ties proportionally. Overlap is the sum of products of the two weights divided by total national high-demand weight.
- A timing check pairs each hospital date with each other GB date in the same month and on the same weekday. Among 334 dates with alternatives, coincidence within one hour was 2.69% on the observed date and 2.72% averaged over alternative dates for the daily sum. These are descriptive comparisons.

Run `.venv/bin/python code/scripts/hospital_profiles/grid.py` from the repository root. `coverage.csv` includes the mean share of the group's historical mean imports represented. `timing.csv` includes seasonal summaries (June–August, September–November, December–February and March–8 May). `overlap.csv` records high-demand overlaps and supporting date counts.

# Grid imports around rain onset

The 77 clinical sites contributed **5,104 matched episodes on 324 onset dates** from June 2023 to May 2025. In the six hours before rain, imports were already 1.91 percentage points lower than on matched dry dates. The gap narrowed during the first 12 hours. Over hours 0–23 the gap was still −1.00 points, a change of +0.91 points from the preceding six hours. **The data give little evidence that the change persists through the next day.**

| Hours from rain onset, inclusive | Wet minus dry | Change from preceding six hours (95% interval) | Change at 11 acute sites (95% interval) |
| --- | ---: | ---: | ---: |
| 0–2 | −0.80 | +1.11 (0.26 to 1.95) | +1.36 (−1.54 to 4.26) |
| 3–5 | −0.75 | +1.16 (0.31 to 2.00) | +1.09 (−2.30 to 4.47) |
| 6–11 | −0.58 | +1.32 (0.34 to 2.30) | +2.17 (−1.99 to 6.33) |
| 12–23 | −1.31 | +0.60 (−0.49 to 1.68) | +1.73 (−2.37 to 5.82) |
| 24 | −2.98 | −1.07 (−2.61 to 0.46) | −1.90 (−7.94 to 4.14) |
| 0–23 | −1.00 | +0.91 (0.16 to 1.66) | +1.71 (−1.68 to 5.11) |

All values use percentage points of each site's mean hourly imports. The 665 acute episodes started from a +1.26 point gap. Acute estimates are imprecise. In the full panel, omitting each trust in turn gave changes of +0.68 to +1.13 points over hours 0–23. Requiring a dry match both before and after the episode gave +1.24 (−0.04 to 2.52) across 1,683 episodes. Among the 546 episodes with at least 3 mm in the first three hours, the estimate was +1.49 (0.39 to 2.59). Some sites contributed only one heavier episode.

## Matching and limits

- Hour 0 is the first hour with at least 0.1 mm of liquid rain after six hours each below 0.1 mm total precipitation. Rain must total at least 1 mm in hours 0–2. We subtracted snowfall water equivalent from ERA5 total precipitation and bounded the result below at zero. We assigned accumulations to the hour ending at the UTC timestamp and matched each hour to its two measured import half-hours in UK local time. We verified totals against the daily weather series.
- At each site we retained the earliest qualifying onset and skipped subsequent onsets within 31 hours of each retained one. We required complete readings for hours −6 through +24, excluding profiles that touch a bank holiday or a clock-change date. Controls use the same site, weekday, local hour and UTC offset 7 or 14 days earlier or later. Each complete control must have less than 0.1 mm precipitation per hour and less than 1 mm in total over 31 hours. Episodes averaged 1.67 dry matches.
- We expressed each reading as a percentage of the site's mean across complete hours on eligible dates. For each episode we subtracted the mean dry profile, then subtracted the mean difference from hours −6 to −1. Episodes receive equal weight within a site and sites receive equal weight. Approximate pointwise intervals cluster by onset year and month across all sites using a t reference. Shared weather, repeated dry controls across months and sparse heavy episodes limit precision.
- Dry profiles may differ in temperature, cloud cover, light, humidity or activity. ERA5 represents a grid cell. Further rain can occur after onset. This comparison cannot isolate rainfall effects or identify mechanisms involving road collisions or emergency attendances.

Run `.venv/bin/python code/scripts/hospital_profiles/lag_hourly.py` for aggregate coverage and hourly profiles.

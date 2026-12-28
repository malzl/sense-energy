# Test of the temperature curve with the readings of summer 2026 (DRAFT, not frozen)

Status: 23 December 2026. No readings after 8 May 2026 have been seen. The weather of summer 2026 (ERA5) is known.

## Question
Does electricity demand keep rising in heat that a site has not had before in the readings?

## Data and rules
- Sites: the 69 sites that are not acute hospitals with combined heat and power, if readings exist for at least 45 days.
- Days: 1 June to 31 August 2026 without the bank holiday on 31 August. A day counts if all its readings pass the
  checks that were used for the earlier data.
- Outcome: mean demand of the day, in % of the mean demand of the site in the estimation period. Second outcome: daily peak.
- Weather: ERA5 daily mean temperature at the site. Comparison within site, month and type of day.

## Main test
Slope of demand above the earlier maximum temperature of each site (readings from December 2022 to May 2026), estimated
from summer 2026 only (`power_2026.py`, function `parts`).

| Outcome | If demand keeps rising | If demand stops rising |
|---|---|---|
| Daily mean, % per deg C | 2.5 (1.4 to 3.5) | 0.1 (-1.1 to 1.0) |
| Daily peak, % per deg C | 5.1 (1.9 to 6.9) | 0.3 (-3.0 to 2.0) |

Ranges: 95 % of the simulations with real weather, real calendar and residuals of 2023 to 2025.
- Daily mean above 1.0: demand kept rising. Below 1.4: the slope was smaller than above 20 deg C in earlier summers.
- Limits: residuals of usual weeks are used, and hot weeks may vary more. New cooling equipment is not known.

## Second test
Demand on the hottest 5 % of days minus other days of the same month and type: 14 % (95 % interval with differences between
summers: -1 to 28 %), daily peak 27 % (-2 to 57 %). This test is weak and is reported next to the main test.

## Before freezing
Hash of the code and of `summer_2026_draft.csv` and `power_2026.csv`, public time stamp, approval of the authors.

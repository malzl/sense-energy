# Bed data and timing

The new **kh03.zip** reproduces all four tables in **nhsbed.zip** after standardising dates, missing values and numbers and removing one blank row from each archive. The second delivery contributes **no new quarter or provider**. It supplies occupied counts for day-only and overnight beds by sector and specialty through 30 June 2024. The rows contain quarter-end labels. They give no publication dates or denominators for occupancy ratios. The [archive comparison](beds_archive.csv) counts nonblank records across the full files. Historical annual observations before 2010/11 appear only in the overnight sector table. NHS England describes the change from annual to quarterly in its [KH03 collection notes](https://www.gov.uk/government/statistics/bed-availability-and-occupancy-data-for-q4-202526).

## Linkage and agreement

The site roster links to provider codes via the prior trust crosswalk. All 62 sites with a 2023/24 ERIC match agree on provider code. Bed information represents the reporting trust, including its services outside the metered sample. A linked site has access to a shared trust value. Repeating that value across sites and intervals does not create independent activity observations.

- Seven SENSE quarters end during electricity observation, from December 2022 to June 2024. Each covers 16 of 18 trusts associated with 63 of 77 sites, including 11 acute hospitals.
- The eight archived NHS England overnight workbooks cover April 2024 to March 2026. Each gives quarterly averages of daily available and occupied beds. They cover the same 16 trusts. Available beds are positive at 15 trusts for total overnight occupancy, representing 60 sites, and at 13 trusts for General & Acute occupancy, representing 43 sites. Both include all 11 acute hospitals. Zero available beds imply an undefined occupancy ratio.
- The specialty and sector views describe the same activity. Sum within either view and avoid summing across them. Day-only totals agree within 0.0001 beds on all 112 trust-quarters. Overnight totals differ beyond that tolerance on two, in December 2023 and June 2024. In the only quarter shared with the archived NHS workbooks, June 2024, specialty totals agree with all 16 revised NHS totals. The sector total differs by 0.46 beds at one trust.

See [coverage by quarter](beds_coverage.csv) and [absolute discrepancies](beds_comparisons.csv). The tolerance allows for rounding of 77 six-decimal specialty counts. The first matched quarter includes time before electricity coverage began.

## What was available by forecast issue?

The [vintage ledger](beds_vintages.csv) records the first release, workbook dates and the date assumed eligible for each local file. The conservative rule allows a stored version from the day after the latest documented release or relevant revision. The loader selects the most recent eligible *quarter* at each 16:30 day-ahead issue. These dates describe possible availability in the public archive. Actual local delivery times are unknown.

For the June 2025 quarter, the [original August release](https://www.gov.uk/government/statistics/bed-availability-and-occupancy-data-for-q1-202526) is missing locally. The revised workbook says 20 November while the [NHS workbook index](https://www.england.nhs.uk/statistics/statistical-work-areas/bed-availability-and-%20occupancy/bed-data-overnight/) lists 25 November. The September return was [released on 20 November](https://www.gov.uk/government/statistics/bed-availability-and-occupancy-data-for-q2-202526), so it takes precedence under either dating. The March 2026 return was [released on 21 May](https://www.gov.uk/government/statistics/bed-availability-and-occupancy-data-for-q4-202526), after the electricity series ended.

The [timeline](beds_issue_timeline.csv) counts eligible, observed site-days across the entire forecast panel before linkage. Only three quarter ends supply context across 340 target dates. These are March, September and December 2025. Reference ages at issue range from 51 to 234 days. [Actual matches](beds_asof.csv) cover 19,599 of 25,206 site-days and 931,759 of 1,199,016 half-hours with a valid total overnight ratio. This supports a test of slowly changing trust context. It cannot measure day-to-day occupancy at individual hospitals. No predictive comparison was performed.

To reproduce, run `.venv/bin/python code/scripts/hospital_profiles/beds.py` from the study root. The optional `--new` argument supplies a different path to the SENSE archive.

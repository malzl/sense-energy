# Hospital infrastructure, patient care and overheating

These are national descriptive checks for [Main](../revision/main.pdf). They cover the English acute hospital estate independently of the 77 clinical sites in the forecasting study. They do not match weather, outages or patients to the study meters.

## What the returns show

NHS England reports total energy use of 11.2 TWh across the English NHS estate in [2025/26](https://digital.nhs.uk/data-and-information/publications/statistical/estates-returns-information-collection/summary-page-and-dataset-for-eric-2025-26). That total includes fuels and sites outside acute care. The analysis below selects the ERIC site types “General acute hospital” (219 sites) and “Specialist hospital (acute only)” (44). Each site code occurs once in 2025/26. The 263 sites belong to 136 trusts.

- **Clinical disruption.** In [the incident counts](clinical_disruption.csv), 157 sites listed at least one incident. ERIC asks for up to three estates incidents per site ranked by disruption to clinical services. We selected entries classified as “Electrical systems” or “Power failure”. There were 58 such entries at 54 sites in 39 trusts. Thirty sites reported positive clinical time lost. The total of 366 hours sums only the clinical hours paired with these 58 entries, counting each ranked entry once. We excluded engineering downtime and did not multiply by recurrence counts. This measures reported clinical time lost among the selected incidents. The records cannot establish a loss of electricity supply due to excess demand, a weather cause, a number of affected patients or a national total for all outages.
- **Overheating.** In [the annual counts](annual_context.csv), 127 sites recorded at least one occurrence in 2025/26. The unit is an occupied ward or clinical area with a daily maximum above 26 °C, the ERIC risk assessment threshold. Two wards on the same day count twice. Across these sites the total was 2,641 area-days. Recording zero does not establish that every ward was continuously monitored. Nothing in these data links a particular overheating report with an electrical fault.
- **Infrastructure investment.** [Kettering General Hospital's account of 6 March 2025](https://www.kgh.nhs.uk/building-a-better--kgh/energy-centre-work-begins-3025) specifically identifies a capacity limit on the hospital's electrical infrastructure. The £57 million was the planned cost of the wider energy centre project, including heating and electrical work. This case cannot establish how common the constraint is or locate it on the distribution network.
- **Patient experience.** [Brooks and colleagues](https://doi.org/10.1136/bmjopen-2022-068298) interviewed hospital staff in England about the hot summer of 2019. Their accounts of patient discomfort and interruptions to surgery provide qualitative evidence independent of the ERIC returns.

## What the connection fields can support

ERIC gives the annual maximum electrical demand in kW and the agreed electrical capacity in kVA. An agreement can cover several connections at a site. Some shared sites and sites without the required information are instructed to enter zero. We required two positive numbers for this check.

| Financial year | Acute sites | Positive demand and capacity | Numerical kW/kVA below 0.90 | From 0.90 to 1 inclusive | Above 1 |
|---|---:|---:|---:|---:|---:|
| 2023/24 | 271 | 241 | 184 | 18 | 39 |
| 2024/25 | 264 | 241 | 188 | 23 | 30 |
| 2025/26 | 263 | 240 | 184 | 23 | 33 |

These bands are diagnostic. We chose 0.90 to inspect near-equal numbers. It has no status as an engineering limit. Calculating the fraction of contracted capacity used at a given moment requires the corresponding apparent power in kVA. ERIC permits a default power factor of 0.8 when converting reported kVA to kW if the actual power factor is unknown. The returns lack measured power factors, synchronised connection-level maxima and a definitive match between each meter and agreement. Reported demand in kW sometimes exceeds the numerical capacity in kVA by orders of magnitude. An apparent exceedance can arise from reporting differences, mismatched coverage or a genuine exceedance of a contracted allowance. A contract also differs from the physical capacity of equipment. We therefore do not estimate how many hospitals have exhausted their grid capacity.

## Reproduction

Run `.venv/bin/python -W error code/scripts/hospital_profiles/infrastructure.py` from the repository root. The [script](../../../../../code/scripts/hospital_profiles/infrastructure.py) uses the cached ERIC site files for [2023/24](https://digital.nhs.uk/data-and-information/publications/statistical/estates-returns-information-collection/summary-page-and-dataset-for-eric-2023-24), [2024/25](https://digital.nhs.uk/data-and-information/publications/statistical/estates-returns-information-collection/summary-page-and-dataset-for-eric-2024-25) and [2025/26](https://digital.nhs.uk/data-and-information/publications/statistical/estates-returns-information-collection/summary-page-and-dataset-for-eric-2025-26). It checks all relevant 2025/26 acute site values against the separate version 2 Excel report, validates the number of ranked entries against the incident counts and checks national totals. The site mix varies between years. The incident comparison uses only 2025/26 because the earlier files use different categories.

The 2025/26 site file and definitions workbook use different identifiers. The extract matches the text headings. This table records the correspondence for verification.

| Measure | 2025/26 site CSV v2 | 2025/26 data definitions |
|---|---|---|
| Maximum demand and agreed capacity | S05_43, S05_44 | S07_25, S07_26 |
| Overheating | S27_04 | S16_07 |
| Total clinical service incidents across categories | S27_07 to S27_09 | S16_01 to S16_03 |
| Ranked incident type | S28_01, S28_07, S28_13 | S17_01, S17_07, S17_13 |
| Corresponding clinical time lost | S28_04, S28_10, S28_16 | S17_04, S17_10, S17_16 |

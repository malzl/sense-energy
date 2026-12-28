# Climate projections used in Main

The [article](../revision/main.pdf) uses these sources on page 2 to explain why resilience matters to hospital estates. The electricity forecasts use weather information available when each forecast was issued. No projected climate values entered fitting, calibration or scoring.

## What the sources support

The [IPCC Sixth Assessment Report, Working Group I, Europe fact sheet](https://www.ipcc.ch/report/ar6/wg1/downloads/factsheets/IPCC_AR6_WGI_Regional_Fact_Sheet_Europe.pdf) assesses the direction of change across Europe. Page 1 gives high confidence in more frequent and intense hot extremes and less frequent cold spells across the emissions scenarios assessed. A decline in frequency still leaves a need for dependable heating.

The [Met Office UKCP18 key results](https://www.metoffice.gov.uk/research/approach/collaboration/ukcp/summaries-headline-findings) give the England numbers. We used the **2022 update** of the land projections. We chose the 20-year period beginning in the NHS target year of 2040 to illustrate the conditions facing the future estate. The [temperature guidance](https://www.metoffice.gov.uk/binaries/content/assets/metofficegovuk/pdf/research/ukcp/ukcp18-temperature-factsheet-january-2026.pdf) describes the projection products. The UKCP18 representative concentration pathways (RCPs) and the IPCC AR6 shared socioeconomic pathways (SSPs) are different scenario families.

### Change in England's mean summer temperature in 2040–2059 relative to 1981–2000

| UKCP18 scenario | 5th percentile (°C) | Median (°C) | 95th percentile (°C) | Workbook row |
|---|---:|---:|---:|---:|
| RCP2.6 | 0.5 | 1.7 | 3.1 | 308 |
| RCP4.5 | 0.4 | 1.7 | 3.2 | 309 |
| RCP6.0 | 0.3 | 1.6 | 3.0 | 310 |
| RCP8.5 | 0.7 | 2.3 | 4.0 | 311 |

Main quotes the median for the low and high emissions scenarios. The percentiles describe uncertainty within each scenario. They give no probabilities for the scenarios themselves. The seasonal means do not describe the hottest day, the temperatures at individual hospitals or the size of an electricity response.

## Source files and reproduction

The three sources were retrieved on 21 December 2026 and cached under `code/data/external/weather/climate_context/`. The raw cache is excluded from version control. The [country and regional extract](ukcp18.csv) preserves the worksheet row numbers, source names, original units and all five percentiles. To reproduce it from the project root, place the [2022 workbook](https://www.metoffice.gov.uk/api/assets/file/ukcp18-key-results-2022xlsx?prefix=assets) in that directory as `UKCP18-Key-results-2022.xlsx` and run the [extractor](../../../../../code/scripts/hospital_profiles/climate_context.py) with `.venv/bin/python code/scripts/hospital_profiles/climate_context.py`.

The extractor checks the workbook digest and reads `Probabilistic Projections v2022`, columns B–K. The 4,000 records cover 20 country and administrative areas, five variables, eight overlapping periods from 2010–2029 to 2080–2099 and five pathways including legacy SRES A1B. Changes are relative to 1981–2000. Temperature is in °C and precipitation in per cent. The workbook supplies separate rows for England, Scotland, Wales and the UK. There is no Great Britain aggregate. The UK row includes Northern Ireland. We used England directly and did not combine regional percentiles.

| Cached file | SHA-256 |
|---|---|
| IPCC_AR6_WGI_Regional_Fact_Sheet_Europe.pdf | `88b764eed7485d371dfb571e5b36b9d35c0a4b1a057499b06bf6479d3a723cc1` |
| UKCP18-Key-results-2022.xlsx | `a155659d7d3f72c22333014f20ce5b8493c9512edb4a2d27af9a2b72310f9c87` |
| UKCP18-Temperature-2026.pdf | `0bc12b87f83a92496172022fb606320e282ee50d77dde7d94d17fdc70c5b0e4f` |

## Limits for later work

The [IPCC Atlas regional series](https://github.com/IPCC-WG1/Atlas/tree/main/datasets-aggregated-regionally) average over broad assessment regions. England-specific UKCP18 summaries are more appropriate for this paragraph. A future hospital stress test would require local, time-resolved weather sequences that preserve the joint behaviour of temperature and sunlight during a spell. We have not downloaded such projections or simulated future hospital loads.

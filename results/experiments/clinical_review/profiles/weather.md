# Weather inputs available for electricity profiles

Run `.venv/bin/python code/scripts/hospital_profiles/weather_inventory.py` from the repository root. This inventory reads local files only. It tests temporal support and completeness for the 77 clinical sites. Predictive value remains to be tested.

## What an issue at 16:30 could use

We assume the 00 UTC forecast cycle from the date of issue was available. The extracts do not establish original dissemination times. Both the 00 and 12 UTC cycles appear in the archive, but using 12 UTC at 16:30 would require separate evidence of publication by then.

Each site-day requires a valid electricity forecast case with at least one original import observation. For each lead, training and validation target days must end before the first forecast issue of the next split. We exclude clock-change dates and require every requested weather field and member at all six-hourly steps bracketing the local target day, without imputation. This includes +18 to +48 h for day one in summer and +24 to +48 h in winter. The forecast resolution stays six hours even when interpolating the values onto the half-hour grid. The counts cover target-day information. Models needing additional inputs before midnight or historical weather require their own checks.

| Archive | Fields checked jointly | Day 1 test site-days | Day 2 test site-days |
|---|---|---:|---:|
| TIGGE control | Temperature, dew point, wind components, precipitation, net solar, cloud | 25,206 / 25,206 | 25,201 / 25,201 |
| TIGGE control plus ten perturbed members | Same | 25,206 / 25,206 | Beyond +48 h |
| IFS Open Data, 51 members | Downward solar only | 23,720 / 25,206 | Beyond +48 h |
| IFS Open Data, 51 members | Temperature, dew point, wind components, precipitation, downward solar | 23,645 / 25,206 | Beyond +48 h |

The complete day-one TIGGE comparison covers 340 dates. The IFS downward solar comparison covers 320 and the joint IFS comparison covers 319. Use paired dates and sites for each comparison. The first 00 UTC run with downward solar in the IFS data was 6 March 2024. The day-one training sample with this field covers 29,346 of 50,690 eligible site-days. IFS grid spacing changed from 0.4° to 0.25° in February 2024. The retained TIGGE GRIB examples use a reduced Gaussian grid. The examples cannot establish a single resolution throughout the archive.

The day-one IFS downward solar paths include all 51 members for every eligible summer site-day in June–August 2024 (6,912 site-days) and 2025 (6,830). Both summers span 92 dates each. The 2024 summer falls in the estimation period and summer 2025 falls in testing. Summer 2023 has no downward solar forecasts in that archive. The current electricity panel ends before summer 2026.

For the next seven calendar days under this issuance rule, the last weather step must reach +192 h from the 00 UTC cycle. The archived TIGGE control ends at +72 h. A day-three to day-seven issued-weather comparison needs additional archived steps. Chaining fresh forecasts issued after 16:30 would leak future information. The local AIFS-ENS files start in September 2026, after all observed meter outcomes in this panel.

## Field interpretation

- Temperature and dew point together support relative humidity and dew point depression. The two 10 m wind components support wind speed. Compute these transformations within member.
- TIGGE includes total cloud cover, net surface shortwave energy and precipitation. Net shortwave accounts for reflected radiation. Use the separate IFS downward shortwave field for incident solar energy. A clear-sky index would require a compatible clear-sky denominator and daylight screening.
- For both forecast archives, difference cumulative radiation and precipitation **within the same run and member** before calculating interval features. Keep the energy totals intact. For a six-hour mean solar flux in W/m² divide interval energy in J/m² by 21,600 seconds. Inspect rounding artefacts before clipping small negative increments. The surviving TIGGE GRIBs label precipitation in kg/m² and cloud cover in percent. Check each other archive's native units before combining features.
- The hourly ERA5 record, the three-hourly ERA5 ensemble of data assimilations, hourly ERA5-Land temperatures and three-hourly CERRA temperature and humidity have full coverage on their respective native grids for the observation period. The NOAA GHCNh temperature blend covers 98.87% of the continuous half-hour grid after station interpolation. These retrospective products can support verification and descriptive plots. They provide no evidence that observed future conditions were available when a forecast was issued.

## Tables

- [Runs](weather_runs.csv) gives actual cycles and requested member counts. [Field availability](weather_fields.csv) requires the full member set at each step. The first and last dates indicate any positive forecast step. Complete runs require every positive step and every site. Control, perturbed and combined sets are separate rows.
- [Cases](weather_cases.csv) and [monthly counts](weather_monthly.csv) align with the existing train, validation and test cases. The field group **weather_core** denotes the joint fields in the table above. Sunshine duration is an extra control-only diagnostic.
- [Horizon requirements](weather_horizons.csv) lists six-hourly bracketing steps and the shortfall for each calendar day. [GRIB examples](weather_grib_examples.csv) documents surviving control and map-file headers. [AIFS runs](weather_aifs.csv) lists header counts only.
- [Verification data](weather_verification.csv) measures coverage on each product's continuous UTC grid between the local start and end of meter coverage, including clock changes. The counts refer to weather availability independent of missing electricity measurements.

The sources are monthly TIGGE site files under `code/data/external/weather/tigge_ens/`, individual IFS run files under `code/data/external/weather/ifs_ens/sites/`, and weather observations under `code/data/interim/`. Earlier merged forecast files omit some source extracts. No restricted site names, codes or coordinates are exported.

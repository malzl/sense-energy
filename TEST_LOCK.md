# SENSE test set

**Active retrospective evaluation, 18 December 2026.** The investigators elected to use the full available retrospective period. The project history below distinguishes a fixed analysis of existing observations from a prospective study. No new evaluation had run when this definition was recorded.

## Current comparison

The clinical cohort includes all 77 sites in 18 trusts. From 1 June 2025 to 8 May 2026 inclusive there are 26,334 scheduled site-days. Use the 23,467 complete eligible site-days across 340 dates. The issue is at 16:30 local time on the preceding day. Require at least 269 observed intervals of the preceding 336 and one of the last 48. Exclude clock changes and require all 48 original target readings. There is no minimum number of prior forecast errors. Use a fallback when a method has limited context.

For development use earlier dates through 30 May 2025 and omit four whole trusts. Sort distinct trust names by SHA-256 of UTF-8 `icml27-sense-retrospective-transfer-v1`, LF, then name. Reserve the first four, which contribute 22 sites and 6,821 evaluation cases. For these sites allow each method to use the same local past at prediction time. Do not use these trusts to tune a method or fit shared rules. This measures transfer of a procedure to additional trusts with local history. At each origin, complete outcome days are available through two days before the target.

The public replication uses the AutoGluon fev_datasets snapshot `d3e7e720f4158eab03ebcb021f1cce779cd92acc`. Use the source timestamps and the stored row order. The schedule covers all six ENTSO-E half-hour series from 1 January to 30 December 2019 and all eight ERCOT hourly series from 1 September 2020 to 31 August 2021. Report missing positions separately. Development stops two calendar days before each period.

| SHA-256 binding | Digest |
| --- | --- |
| Raw SENSE delivery | `b5938864704418743b102dc0393745dda724c73af7cb919d99b4da20b5de4418` |
| Clinical roster | `cbf25fa0c6ac25b228b86670eaf0f8caa329382bb1a94f8f3510eb0786c179f2` |
| Eligible SENSE cases | `386e62e9ff7b1825bfad312ef3cfc69b9858a3411de7e859bac8687850cdcb0e` |
| Public schedule | `58134a0359766802977a7759855724912c719c878add6f4f65797f04e87a0422` |

[split.py](code/scripts/icml_2027/split.py) specifies the byte encodings. Each eligible SENSE line contains ISO date, numeric roster position, lead and transfer flag in chronological then roster order. The public schedule uses source, ISO date, row and lead. Fields are separated by commas and lines end with LF. Only hashes and aggregate counts leave the local analysis.

## Additional public customer panel

The public grid series represent regions. To test transfer to individual customers we also use the [UCI Portuguese meter data](https://doi.org/10.24432/C58C86). This addition on 18 December followed the first regional pilots and precedes any new UCI experiment. Keep the 323 series with positive energy over the first 90 days of 2012, sorted by SHA-256 of their public meter labels. Use only the first 64 for development through 30 December 2013, and evaluate all 323 over 2014. Exclude the two local clock changes and use the same eligibility rule for past and target readings. Zeros remain as recorded. The half-hourly value is the average of the two quarter-hour observations ending in the interval.

The SHA-256 of the original ZIP is `f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1`. The unfiltered schedule digest is `542b3b030e4928a43b2a3166bc5654b82de142d449bb34d4e45c1c39f18791ce` with public source label `uci`.

## Public observations collected after model release

The [US hourly temperature series](https://registry.opendata.aws/noaa-ghcnh/) are an independent public check. All readings date from 2025, after the release of the frozen Chronos-Bolt Tiny weights. The [file list](code/scripts/icml_2027/noaa_manifest.json) was drawn by hash from 2,118 eligible public stations. The list is independent of the locations of the clinical sites. The [loader](code/scripts/icml_2027/noaa.py) retains the last valid temperature in each UTC hour and preserves missing hours. It uses no future interpolation.

The 64 stations have 384 scheduled two-day cases at 6 origins. Use UTC indices starting at 864 with stride 1,344 hours. Require 269 of 336 historical values and 63 of 63 subsequent values at all seven shifts specified in the development experiment. This leaves 201 paired cases across 61 stations. Only four cases qualify at the fifth origin. Report uncertainty over dates as well as stations. Use raw degrees Celsius for the score, with no division by a mean near zero.

| SHA-256 binding | Digest |
| --- | --- |
| NOAA file manifest | `26b6663861aacd864e5e13954b261307fbc38791732e52e8530f6acea67569d4` |
| Station file order | `c02d767a44962cae7a562b82702626131475582b65f4cd67733fff83007ca3ad` |
| Eligible NOAA cases, first forecast hour and station column separated by comma and LF | `4758d5b8e65c94f93d02cdb0815c58f4eb42ac86625d59f4dec0ea72b439dc79` |

## Coverage of the available records

The raw source is the NHS trust consumption Parquet delivery under `code/data/external/`. Counts refer to distinct non-null meter identifiers, site codes and recorded trust names. Time bounds are dates as stored. We used identifiers and timestamps for counts only. No site or trust identifiers are included here.

| Scope | Rows | Meters | Site codes | Trusts | First date | Last date |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| All fuels and reading types | 21,315,603 | 608 | 284 | 25 | 1 Mar 2021 | 8 May 2026 |
| Half-hourly electricity, types 1–3 | 9,265,353 | 170 | 134 | 24 | 7 Dec 2022 | 8 May 2026 |
| Half-hourly actual electricity, type 1 | — | 169 | 133 | 24 | 7 Dec 2022 | 8 May 2026 |

The final timestamp for electricity is 23:30 on 8 May. The [public catalogue description](https://www.sdruk.ukri.org/find-data/featured-datasets-and-tools/energy-use-in-nhs-hospitals/) covers March 2021 to May 2026 for the wider holding and describes updates as annual subject to continued permissions. Its 282 sites and the 284 raw codes count different units. Raw codes include placeholders. A definitive mapping of the two totals has not been established. The [existing clinical roster](code/scripts/hospital_forecast_v2/build_panel.py) has 84 meters at 77 sites in 18 trusts. Earlier or later dates for weather, calendars, site descriptors and publication files cannot extend the electricity observations.

## Prior exposure

The [earlier clinical study](results/papers/icml_forecast_resolution/main.pdf) and [its evaluation script](results/papers/icml_forecast_resolution/analysis/clinical.py) used 21,240 complete site-days from 30 June 2025 to 8 May 2026. Reconstruction from the prior one-day case ledger, with 28 earlier completed forecasts required, gives the following overlap.

| Candidate period within the old extract | Previously scored cases | Sites | Trusts |
| --- | ---: | ---: | ---: |
| 9 February to 8 May 2026 | 5,733 | 74 | 17 |
| 9 November 2025 to 8 May 2026 | 12,416 | 77 | 18 |

Earlier studies also used data outside the clinical roster. The rhythm panel under `results/experiments/drivers/rhythm/cache/` includes 134 electricity site codes from all 24 trusts. The day embeddings under `results/experiments/jepa/` cover all 24 trusts, including from February 2026. These studies used different outcomes and models. They rule out calling any entire trust unexamined in this research programme. The [previous protocol](results/papers/icml_literature_review/pfn_general/calibration/protocol.md) describes the earlier hospital comparisons as exploratory.

## Archived schedule for a possible extension

The request left the number of months and trusts open. The proposed calendar uses the six most recent complete months before the 18 December request, 1 June to 30 November 2026 inclusive. It uses all 77 positions in the existing clinical roster and no additional whole trusts because none is verified untouched. The historical roster stays fixed. This would test later dates at known sites. No result from this design would establish performance at an unseen trust.

The candidate list includes all 183 local calendar dates, including the clock change, at a one-day lead, with no filter on demand, data completeness or forecast quality. The issue time is 16:30 local time on the preceding day. The 14,091 positions are expected site-days, **not available observations**. The first target predates this request. Before use, establish that any new delivery has never entered exploratory studies. Keep the entire extension outside development, including the intervening days in May needed for recent history.

The schedule contains one ASCII line per position in ascending target-date order, then by the original numeric roster index `j` from 0 to 76. Each line is `YYYY-MM-DD,j,1` with an LF, no header or leading zero on the index. The final field is the lead in days. Generate it without accessing any data by running `python code/scripts/icml_2027/phase_one.py`.

| Record | Value |
| --- | --- |
| SHA-256 of proposed schedule | `24cf0e09eed031f69a924ac850ec852ec447802a2398545632725e31988decc2` |
| Verified roster and delivery binding | Pending |
| Final case list SHA-256 | Unavailable |
| Final evaluations for this request | 0 |

The archived extension is outside the present analysis.

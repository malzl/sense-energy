# SENSE test set

**Blocked at the inventory stage on 18 December 2026.** The current extract provides zero dates beyond the last previously evaluated period. No final evaluation has run for this request. A reproducible schedule for a later delivery is reserved below. There is no verified hash of an available and previously unseen test set.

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

## Reserved schedule for an extension

The request left the number of months and trusts open. The proposed calendar uses the six most recent complete months before the 18 December request, 1 June to 30 November 2026 inclusive. It uses all 77 positions in the existing clinical roster and no additional whole trusts because none is verified untouched. The historical roster stays fixed. This would test later dates at known sites. No result from this design would establish performance at an unseen trust.

The candidate list includes all 183 local calendar dates, including the clock change, at a one-day lead, with no filter on demand, data completeness or forecast quality. The issue time is 16:30 local time on the preceding day. The 14,091 positions are expected site-days, **not available observations**. The first target predates this request. Before use, establish that any new delivery has never entered exploratory studies. Keep the entire extension outside development, including the intervening days in May needed for recent history.

The schedule contains one ASCII line per position in ascending target-date order, then by the original numeric roster index `j` from 0 to 76. Each line is `YYYY-MM-DD,j,1` with an LF, no header or leading zero on the index. The final field is the lead in days. Generate it without accessing any data by running `python code/scripts/icml_2027/phase_one.py`.

| Record | Value |
| --- | --- |
| SHA-256 of proposed schedule | `24cf0e09eed031f69a924ac850ec852ec447802a2398545632725e31988decc2` |
| Verified roster and delivery binding | Pending |
| Final case list SHA-256 | Unavailable |
| Final evaluations for this request | 0 |

## Before any pilot or final score

1. Confirm the authorised environment, intended use and output conditions. In that environment, the optional `--inventory PATH` argument to the script returns only aggregate coverage from metadata columns.
2. Obtain an untouched delivery or document the explicit decision to use a retrospective reserve. For a new delivery, bind the roster membership, source version and available case identifiers to the intended dates in a local manifest. Record the hash and aggregate coverage only. If coverage differs, resolve the date definition without using outcome values. Do not silently shorten the period or restrict the sites.
3. Enforce the split before any pilot. Freeze missing data, clock changes, baselines, metrics, and the analysis before the single evaluation. Keep the scheduled denominator and account for every missing outcome. A clean rebuild must consume the immutable result of that one evaluation without reselecting models or rescoring the test set.

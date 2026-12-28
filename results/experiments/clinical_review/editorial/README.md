# Forecasting peak electricity imports and scheduling heat storage at English hospitals

[Article](draft/main.pdf) · [Supplementary Information](draft/supplements.pdf) · [Overleaf](nhs_hospital_forecasting_overleaf.zip) · [Supplementary Software](supplementary_software.zip) · [Data 1](draft/supplementary_data_1.csv) · [Data 2](draft/supplementary_data_2.csv)

For further edits use the **[full working manuscript](../profiles/revision/main.pdf)** and [current figure brief](../profiles/figure_agent/README.md). The working files were restored from the [15 December archive](archive/2026-12-15_editorial.zip). This directory preserves the 16 December heat-storage version. The [experiment record](../revision/README.md) documents the underlying comparisons. The article retains the existing test dates. The heat-storage results are simulations.

## Evidence for the revision

| Question | Where to read | What the comparison establishes |
|---|---|---|
| How well do we forecast? | Main Table 1 and Fig. 4, Supplementary Tables 2–5 | On 1,199,016 common half-hours, Chronos-3 Large with temperature had lower day-ahead CRPS than the refitted weather trees and the weather network at all 77 sites. Model choice, inputs and context length all matter. |
| Does more weather or activity data help? | Figs. 3, 5 and 6, Supplementary Figs. 2 and 3 | Issued temperatures add information beyond seasonal profiles. Nearby readings add little in this comparison. The common December change in phone counts leaves its interpretation open. |
| Does half-hourly calibration carry over to maxima? | Main Table 2, Supplementary Tables 7–11 and 13 | With a common grid, the direct maximum model improved peak CRPS and interval coverage. It supplies no time of occurrence. |
| What can a four-hour cut achieve? | Main Table 3, Supplementary Tables 12 and 14 | A 10% cut could reduce the daily maximum by the full 10% on 918 of 3,043 days even in hindsight. The test requires one continuous period. Eight separate half hours would give 1,382 days. The supplied 42% figure could not be reproduced under either definition. |
| How sensitive are results to generation and weighting? | Supplementary Table 15 and surrounding text | The gain in daily reduction fell to 0.22 percentage points with prior-import weights and to 0.32 points without the lowest importer. The sustained increases cannot identify generator trips. |
| Why distinguish existing imports from electrification? | Main Fig. 7, Supplementary Tables 16 and 17 | Six eligible hospitals in five trusts, 1,789 days. Holding scenarios fixed, optimising kW after recharge improved mean peak reduction by 0.52 points. On the same days, the advantage over recent comparable days with the same objective was 0.007 points. |
| What did extra quantiles change? | Supplementary Tables 13–14 and 16, Supplementary Data 2 | With all 103 quantiles, 28 and 560 profiles yielded 2.155% and 2.146% mean reductions. The subdivisions reuse the original weather trajectories. |
| What use could a trust peak have? | Supplementary Fig. 4 | The example concerns hypothetical pooled reserve procurement. There is no evidence for a pooled contract across separate connections. |

The earlier comparison using archived forecasts gave 75.76% capture. Repeated inference gave 75.24%, the value used for the main results. The difference is sensitive to numerical batching. Keeping batches fixed reproduced the common quantiles exactly across output resolutions in 128 checks. Supplementary Table 12 retains the earlier controls, with the repeatability check on page 22.

## Working files

Edit [main.tex](draft/main.tex), [supplements.tex](draft/supplements.tex) and [additional_results.tex](draft/additional_results.tex). [Build instructions](draft/BUILD.md) and [data dictionary](draft/README.md) are included in both source archives. [Figure notes](FIGURE_BRIEF.md) identify new plotting scripts. The two source archives contain the same files at their root.

From the repository root, the following commands rebuild both PDFs, update the experiment manifest and test the exports. The last two stages use the local research environment. The Overleaf project alone suffices to typeset the documents.

```sh
python3 results/experiments/clinical_review/editorial/draft/build.py
bash results/experiments/clinical_review/revision/reproduce.sh pack
.venv/bin/python results/experiments/clinical_review/editorial/export.py
```

[Software instructions](SOFTWARE.md) explain the restricted data dependencies. Local source and software archives have not been submitted or deposited. Before submission, the authors should verify their declarations, confirm disclosure permissions for the packages, decide on public code archiving and check any related-work disclosures. No provider explanation for the December shift has been received in this analysis.

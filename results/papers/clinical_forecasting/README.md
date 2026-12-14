# Timing and predictability of peak electricity demand at hospitals and clinics in England

[Full manuscript](main.pdf) · [Article in journal order](journal_order.pdf) · [Supplementary materials](supplementary_materials.pdf) · [Outline and abstract](outline.md) · [LaTeX source](manuscript_source.zip)

The [previous draft](archive/before_prose_revision/main.pdf) has the outline for Main and the earlier Results and captions. The revised Main explains when electric heating could coincide with existing peaks. Figures 1 and 4 follow a forecast for the same Thursday at one inpatient site. Supplementary Tables 1 and 2 on page 28 give the detailed site profiles and paired changes in forecast accuracy. Discussion remains an outline.

The [comparison of ten papers and four further studies by Ramit Debnath and colleagues](title_and_abstract_review.md) explains the choice of title, the opening and the two forecast comparisons. The [version before the abstract review](archive/before_abstract_review/main.pdf) is available for comparison.

The [full manuscript](main.pdf) and [focused copy](focused/main.pdf) contain the same 36 pages. The title page includes the abstract. Main starts on page 2, Results on page 4, Discussion on page 15 and Methods on page 16. References and declarations occupy pages 19 and 20. The supplementary materials begin on page 21. The separate article uses Introduction and places the availability statements before References, following the [Nature Communications section order](https://www.nature.com/documents/ncomms-formatting-instructions.pdf).

The seven main figures appear on pages 3, 5, 6, 8, 10, 11 and 14. Figure 6 shows the temperature forecasts and Fig. 7 shows coincident peaks within trusts. The three supplementary figures appear on pages 27, 32 and 34. [Supplementary Fig. 3](focused/figure_code/preview/supplement_spatial.pdf) shows the comparison by distance, temperature and information at other sites. The [plotting scripts](focused/figure_code/), [panel outputs](focused/figure_code/out/) and [previews](focused/figure_code/preview/) accompany the figures. The [prior review](focused/figure_code/review/) refers to the previous pagination. The [previous manuscript](archive/before_spatial_revision/main.pdf) includes the first analysis of proximity in the main text. The [earlier manuscript](archive/before_proximity/main.pdf) predates that analysis. Earlier drafts are in [before the full manuscript](archive/before_full_manuscript/) and [before the study design figure](archive/before_study_design/). The manuscript source includes the figure PDFs and bibliography. It excludes meter records, visit data, site identifiers, model files and research scripts.

## Sample and forecasts

The 84 meters at 77 clinical sites in 18 trusts provided 4,434,289 observed half-hourly site totals from 7 December 2022 to 8 May 2026. A site with several meters contributes at most one observation in each half-hour. The study distinguishes 11 acute hospitals, 26 other inpatient sites and 40 other clinical sites. These are counts of sites within participating trusts. The sample does not represent every hospital in England.

The [summary calculation](analysis/study_summary.py) reproduces these counts, the weekend and bank holiday reductions by site type, the timing of peaks and the joint comparison of calendar and daily temperature forecasts against meter readings alone. The comparison uses 1,199,016 eligible observations in the test period. Run the script from the repository root with the project Python environment and access to the original study files.

## Forecast accuracy

All forecast comparisons in the manuscript use the continuous ranked probability score (CRPS). The score integrates the predictive distribution implied by the supplied quantiles, with linear interpolation and constant tails. At a site, 100 times mean CRPS in kWh divided by mean half-hourly imports during estimation gives the reported percentage. Lower scores indicate greater accuracy. A difference of 0.50 percentage points is a difference between two such scores. The denominator for a trust is the sum of the corresponding site means. The event and visit analyses use the averaging order described in Methods. Interval coverage and width are descriptive diagnostics.

We changed the reporting score after inspecting the initial results. The archived experiments used the weighted interval score (WIS) for certain comparisons and for kernel parameter selection. We retained the original validation choices, forecast dates and fitted models. We recomputed CRPS from predictions, including the paired intervals for the contrasts in the paper. We fitted the visit models again because the earlier summary did not retain the necessary quantiles. The original decision rule for the separate June 2024 to May 2025 weather comparison referred to WIS. A retrospective CRPS comparison cannot establish that the original rule was met.

## Supplementary analyses

Supplementary Tables 4 and 5 report the sensitivity to site weights and bounds for missing meter readings. Supplementary Table 6 on [page 13 of the supplementary materials](supplementary_materials.pdf#page=13) reports the magnitude and direction of SHAP contributions to the median forecast from LightGBM fitted once. The [method details](supplementary_materials.pdf#page=4) describe sampling and scale. The contributions explain this fitted median before quantile sorting. The comparisons of forecast accuracy use CRPS.

[Supplementary Data 1](supplementary_data_1.csv) gives estimates and sampling standard errors for each of the 37 predictors and five groups. Each estimate is a percentage of mean half-hourly imports during estimation, averaged equally across sites. The standard errors reflect sampling of the half-hours alone. Group totals use the sum of signed contributions at each half-hour before the absolute value is taken. To reproduce the CSV and the table from the [aggregate estimates](robustness/shap/README.md), run `.venv/bin/python results/papers/clinical_forecasting/robustness/shap_table.py` from the repository root.

## Evidence for the manuscript

- [Site and model comparisons](analysis/benchmark.csv), [paired changes](analysis/pairs.csv), [meter and site selection](analysis/sample.csv) and [input delays](analysis/delay.csv). The 57 original forecasts and [15 additional forecasts](robustness/additional.csv) cover 18 methods at four leads. Supplementary Table 3 presents all 72 scores.
- [Visits and clinical activity](visits/README.md) and [forecasts at previously omitted trusts](analysis/visits_crps.csv). Daily visits can include staff and repeat visits. The separate forecast comparison assumes that the latest count was available the next afternoon. Neither delivery times nor revisions are known.
- Figure 4 compares [forecast leads](focused/figure_code/out/fig2b_lead_data.csv) and [lengths of meter history](focused/figure_code/out/fig2c_history_data.csv). Figure 6 uses 51 forecasts for the two maps of ensemble spread and 11 for the [daily series](focused/figure_code/out/weather_year_data.csv). Only the control forecast entered the electricity forecasts.
- [Calendar](calendar/README.md), [weather](weather/notes.md), [temperature scores](robustness/temperatures.csv) and [paired differences](robustness/temperature_pairs.csv). The [earlier comparison](audit_dec/forecast_gains.csv) is retrospective and covers Chronos-3 Large. The earlier period overlaps estimation for LightGBM. The seasonal reference for that year also uses later dates. [Changes across sites](audit_dec/cold_vs_hot.csv) use the calendar alone as the reference for gains from temperature.
- [Meter criteria for three years](../../experiments/hospital_forecast_v2/sensitivity/eric_years_summary.csv) and [paired differences for 48 and 39 sites](../../experiments/hospital_forecast_v2/sensitivity/eric39.csv). The latter file contains several analyses. The manuscript uses the rows labelled focused and crps. The 2024/25 and 2025/26 returns were used retrospectively for description and sensitivity checks.
- [Site peaks](analysis/site_peaks.csv), [paired changes](analysis/peak_pairs.csv), [the comparison at 28 probabilities](robustness/dependence/pairs.csv), [refitted LightGBM](robustness/refit_peaks/), [the same days at half-hourly resolution](analysis/matched_profiles.csv) and [aggregation across sites](hierarchy/notes.md). The 81.2% coverage in Table 2 refers to the full half-hourly sample. The 81.4% in Results uses only the 21,240 complete site-days that contributed to the peak analysis and gives sites equal weight. The 69.9% coverage of peaks uses those same days and weights.
- [Geographical proximity and peak calibration](proximity/README.md), [paired comparisons](proximity/conditional_peaks.csv) and [checks of the supplementary table](proximity/verify.py). The analysis distinguishes simultaneous errors from information available at issue. In an exploratory comparison, estimates from other trusts improved on local adjustments alone for daily peaks. Page 13 reports the peak forecasts, page 26 describes the estimation, page 34 presents spatial comparisons and page 36 compares five approaches to calibration. The [code and aggregate results](proximity_analysis.zip) exclude restricted inputs.
- The [NHS targets](https://www.england.nhs.uk/greenernhs/a-net-zero-nhs/) distinguish 2040 for directly controlled emissions and 2045 for emissions the NHS can influence. The [green plan guidance](https://www.england.nhs.uk/long-read/green-plan-guidance/) includes heat decarbonisation. Site imports describe existing supplies. The analysis does not estimate heat pump demand, spare capacity or emissions reductions.

## Reproduction

Run `python3 build.py` from the extracted archive with pdfLaTeX and BibTeX installed. The script first builds the complete manuscript, then uses its cross-references to compile the separate article and supplement. The archive requires no access to the project data.

## Earlier analysis scripts

The commands below regenerate earlier tables and figures. Run them in a separate working copy to preserve the current manuscript files. To compile the current manuscript, use the build instructions above.

Within the repository the calculations use the project environment, the governed input files, the archived forecasts under `results/experiments/hospital_forecast_v2` and the plotting helpers under `results/papers/advance_information_ncomms/figures`. Run the following commands from the repository root. The visits comparison refits 210 quantile regressions and takes longer than the other comparisons.

```bash
paper=results/papers/clinical_forecasting
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for script in benchmark delay temperature peaks same_days visit_transfer; do
    .venv/bin/python "$paper/analysis/$script.py" || exit 1
done
for script in calendar/calendar_scores weather/temperature hierarchy/compute hierarchy/verify visits/visits_data; do
    .venv/bin/python "$paper/$script.py" || exit 1
done
.venv/bin/python "$paper/analysis/tables.py"
.venv/bin/python "$paper/analysis/check.py"
.venv/bin/python "$paper/build.py"
```

The temperature script checks for completed forecast arrays and skips incomplete comparisons. Rerunning it after the other analyses finish will add results to its two CSV tables. It does not update the written results. Each figure directory contains its own plotting code. The scripts in `analysis` write directly to `figures`. Copy the panel PDFs from the other four directories into `figures` after regenerating them. The original coverage and quantile calibration panels are unchanged. Keep data sources and attribution with any circulated manuscript.

# Forecasts of electricity imports at NHS clinical sites

[Manuscript](main.pdf) · [Results and Methods in bullet points](outline.md) · [LaTeX source](manuscript_source.zip)

The [main manuscript](main.pdf) matches the [focused draft](focused/main.pdf). The six main figures appear on pages 2, 3, 4, 6, 8 and 11. The two supplementary figures appear on pages 20 and 24. The [plotting scripts](focused/figure_code/), [panel outputs](focused/figure_code/out/) and [previews](focused/figure_code/preview/) accompany the new figures. The [previous PDF and source archive](archive/before_study_design/) remain available. The source archive includes the figure PDFs and the bibliography. It excludes meter records, visit data, site identifiers, model files and research scripts. The original paper and the experiment directories remain separate.

## Forecast accuracy

All forecast comparisons in the manuscript use the continuous ranked probability score (CRPS). The score integrates the predictive distribution implied by the supplied quantiles, with linear interpolation and constant tails. At a site, 100 times mean CRPS in kWh divided by mean half-hourly imports during estimation gives the reported percentage. Lower scores indicate greater accuracy. A difference of 0.50 percentage points is a difference between two such scores. The denominator for a trust is the sum of the corresponding site means. The event and visit analyses use the averaging order described in Methods. Interval coverage and width are descriptive diagnostics.

We changed the reporting score after inspecting the initial results. The archived experiments used the weighted interval score (WIS) for certain comparisons and for kernel parameter selection. We retained the original validation choices, forecast dates and fitted models. We recomputed CRPS from predictions, including the paired intervals for the contrasts in the paper. We fitted the visit models again because the earlier summary did not retain the necessary quantiles. The original decision rule for the separate June 2024 to May 2025 weather comparison referred to WIS. A retrospective CRPS comparison cannot establish that the original rule was met.

## Evidence and scope of the earlier analyses

- [Site and model comparisons](analysis/benchmark.csv), [paired changes](analysis/pairs.csv), [meter and site selection](analysis/sample.csv) and [input delays](analysis/delay.csv). The 57 available combinations of forecast and lead agree with the archived CRPS to within one millionth of a percentage point. Absent longer leads have a dash in Table 1.
- [Visits and clinical activity](visits/README.md) and [forecasts at previously omitted trusts](analysis/visits_crps.csv). Daily visits can include staff and repeat visits. The separate forecast comparison assumes that the latest count was available the next afternoon. Neither delivery times nor revisions are known.
- [Calendar](calendar/README.md), [weather](weather/notes.md), [temperature scores](analysis/temperatures.csv) and [paired differences](analysis/temperature_pairs.csv). Only complete, matched forecasts enter the paper. The temperature comparison uses the once fitted LightGBM model. The two refits with temperature and the comparison of all three forecasts for the earlier year were incomplete at the time of this revision. The earlier year overlaps estimation for LightGBM. Temperatures for the seasonal reference for that year also use later dates.
- [Site peaks](analysis/site_peaks.csv), [paired changes](analysis/peak_pairs.csv), [the same days at half-hourly resolution](analysis/matched_profiles.csv) and [aggregation across sites](hierarchy/notes.md). The 81.2% coverage in Table 2 refers to the full half-hourly sample. The 81.4% in Results uses only the 21,240 complete site-days that contributed to the peak analysis and gives sites equal weight. The 69.9% coverage of peaks uses those same days and weights.
- The [NHS targets](https://www.england.nhs.uk/greenernhs/a-net-zero-nhs/) distinguish 2040 for directly controlled emissions and 2045 for emissions the NHS can influence. The [green plan guidance](https://www.england.nhs.uk/long-read/green-plan-guidance/) includes heat decarbonisation. Site imports describe existing supplies. The analysis does not estimate heat pump demand, spare capacity or emissions reductions.

## Reproduction

From an extracted copy of the archive, run `python3 build.py` with pdfLaTeX and BibTeX installed. Alternatively compile `main.tex` with pdfLaTeX, BibTeX and two further pdfLaTeX passes. The source archive needs no access to the project data.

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

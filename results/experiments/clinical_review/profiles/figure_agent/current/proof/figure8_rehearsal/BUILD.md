# Nature Communications manuscript

Select **main.tex** in Overleaf for the article or **supplements.tex** for the supplementary materials. Each compiles independently with pdfLaTeX. The article also uses BibTeX. See [the project guide](README.md) for cross references.

For a local build run `python3 build.py` with TeX Live installed. The script checks figure panels and references and writes **main.pdf** and **supplements.pdf**. **supplementary_data_1.csv** contains the aggregate SHAP contributions and sampling standard errors for Supplementary Table 6.

Run `python3 build.py --overleaf` to compile from just the referenced panels, check the two numbering lists and refresh the local Overleaf archive. The archive includes the two source documents, referenced figure PDFs, bibliography, reading guide and supplementary data. The build performs no upload.

## Figures and scores

The [geographical comparison](../geography/README.md) uses the Figure 2 period and complete site-days. Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python code/scripts/hospital_profiles/paper_geography.py` from the repository root before packaging changes to Supplementary Data 4. The [geography script](../figure_agent/current/geography/fig_geography.py) draws Figure 3.

Run `.venv/bin/python results/experiments/clinical_review/profiles/revision/export_figures.py` from the repository root after compilation. The script uses pypdf. It checks the numbering and exports the eight full-page figures to [figures_1-8.pdf](figures_1-8.pdf), plus one PDF per figure.

Figure 2e,f use the former Supplementary Figure 2a,b. [Current figure notes](../figure_agent/current/README.md) identify the integrated panels. Figure 1e shows the four real forecasts issued after Easter. Figure 4 shows seven-day CRPS and MAE, CRPS by reported CHP units and CRPS by day type. Figure 5 shows errors across sites and for daily peaks. [figures34.py](../figure_agent/current/figures34.py) draws the earlier versions of Figures 4c,d and 5b–d from the aggregates written by [the peak scripts](../../../../../code/scripts/hospital_peaks/). Figure 6 compares demand under different weather conditions using ERA5 and Figure 7 shows the value of the weather forecasts, both drawn by [fig5_weather.py](../figure_agent/current/fig5_weather/fig5_weather.py) and [fig6_forecasts.py](../figure_agent/current/fig5_weather/fig6_forecasts.py). Figure 8 compares activity with electricity demand. Tables 2 and 3 compare calendar and temperature inputs. Supplementary Table 14 holds the additional comparisons. See the [integration notes](../figure_agent/current/BRIEFING.md) for the original proofs. The edits have been applied and revised. Do not rerun the one-time integration over this edition. Panel filenames retain their original numbers.

The [calendar script](../../../../../code/scripts/hospital_profiles/paper_calendar.py) reproduces the descriptive summaries and verifies the Figure 2a profiles. [The high-demand script](../../../../../code/scripts/hospital_rolling/paper_high_demand.py) reads local forecasts on the scoring host, verifies ordinary scores against the April benchmark, and writes Supplementary Data 2 and the figure tables. Set numerical libraries to one thread per process. Use `--report-only` to reuse verified local block totals. [The table script](../../../../../code/scripts/hospital_rolling/paper_benchmark.py) with `--hours 24` reproduces the ten original Table 1 rows. The [TimeXer report](../../../../../code/scripts/hospital_transformer/report.py) supplies the eleventh and a separate SARIMA sensitivity. After scoring the transformer use its report with the arguments `history calendar temperature solar` to refresh both aggregate inputs before regenerating Supplementary Data 2 and 3. Use `--audit` on the scoring host to recompute the weekly intervals independently.

The article uses daily issues. A cadence change requires updated figures, high-demand scores, table, text and supplementary results together. The separate calendar-day analysis uses its own splits.

The [temperature proofs](../figure_agent/current/temperature/CHECKS.md) supply `fig1d_temperature`, `temperature_crps_calendar` and `changes_four`. The captions in the live article and supplement are the edited versions.

For the CHP and weekday checks in Figure 4c,d and the variation in Supplementary Figure 7b, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python code/scripts/hospital_rolling/paper_site_errors.py --issues` from the repository root on the private scoring host. This reads the completed daily issue scores, the high-demand block totals and the ERIC returns. Omitting `--issues` reproduces the primary scores, shares, associations and sensitivity checks from local files alone. The extra flag also checks errors at identical targets, by weekday and by direction. Keep individual site results on the private host.

For Figure 5b–d, the [peak summaries](../figure_agent/current/fig4_peaks/data/) come from [drivers.py](../../../../../code/scripts/hospital_peaks/drivers.py), [peak_summary.py](../../../../../code/scripts/hospital_peaks/peak_summary.py) and [exceed.py](../../../../../code/scripts/hospital_peaks/exceed.py). The [four-panel layout](../figure_agent/current/figure4_2x2.py) supersedes the [earlier exports](../figure_agent/current/out34/). The figure agent applied `apply_figures34.py` on 22 December 2026 at 17:13 UTC. Base future edits on the live LaTeX files.

## Additional inputs

Use the repository Python on the private scoring host with one BLAS and OpenMP thread. The three scripts below are in [hospital_rolling](../../../../../code/scripts/hospital_rolling/).

1. Run `paper_joint.py --smoke` to check the nonspatial input set, forecast replay and clock boundaries. Run `paper_joint.py` for the extra daily LightGBM comparison. It uses the same daily protocol and private archive as the original fits. It adds no tasks to the active queue.
2. Run `paper_inputs.py` when the required daily reports and per-issue scores are available. The script verifies matched cases, the benchmark and confidence limits, then exports the aggregate comparisons to Supplementary Data 3 and the figure workspace.
3. Run `paper_input_rows.py` to check the signed changes, scores, intervals and site counts in the article. The optional `--write` flag refreshes the four marked blocks in the article and supplement from the CSV. This step only needs the article and Supplementary Data 3. Recompile both documents and export the figures after updating rows.

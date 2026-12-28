# Research results

The [forecasting handoff](../HANDOFF.md) accompanies the [hospital briefing](briefings/hospital_forecasting_deck/hospital_forecasting_deck.pdf) and records the experiments completed since the manuscript draft.

The [hospital manuscript](experiments/clinical_review/profiles/revision/main.pdf) covers 77 English NHS sites. Continue from the [current LaTeX source](experiments/clinical_review/profiles/revision/main.tex) and [supplement](experiments/clinical_review/profiles/revision/supplements.tex). [Figure pages](experiments/clinical_review/profiles/revision/figures_1-6.pdf) · [Overleaf package](experiments/clinical_review/profiles/revision/nhs_hospital_forecasting_overleaf.zip) · [Analysis notes](experiments/clinical_review/profiles/README.md)

The [earlier manuscript](papers/hospital_forecasting/main.pdf) and [its source package](papers/hospital_forecasting/manuscript_source.zip) remain available for comparison.

| To find | Open |
|---|---|
| Current benchmark, forecasts and calibration | [Study design](experiments/clinical_review/profiles/rolling/README.md) · [Calibration checks](experiments/clinical_review/profiles/rolling/recalibration/README.md) |
| Earlier forecast experiments | [Main cohort](experiments/hospital_forecast/main/) · [2024 mobility cohort](experiments/hospital_forecast/mobility/) |
| Earlier benchmark reports and workbooks | [Forecast benchmarks](reports/hospital_forecast/hospital_forecasting_extended.pdf) · [Lead times](reports/hospital_forecast/horizon_report.pdf) · [Feature engineering](reports/hospital_forecast/feature_engineering_report.pdf) · [Cross-site dependence](reports/hospital_forecast/copula_report.pdf) · [Benchmark reports and workbooks](reports/hospital_forecast/README.md) |
| The earlier whole-trust transfer study | [Transfer paper](papers/trust_transfer/transfer_paper.pdf) · [Word draft](papers/trust_transfer/transfer_paper.docx) · [Experiment outputs](experiments/trust_transfer/) |
| Programme findings and subject reports | [Illustrated results site](site/index.html) · [Findings and corrections](reports/findings_map.md) · [Research directions](reports/research_directions.md) |
| Mobility, weather and traffic studies | [Mobility handover](experiments/updated_mobility/traffic_demand_handover.md) · [Site and trust demand](experiments/updated_mobility/demand_hierarchy/hospital_demand.pdf) · [Thermal covariates](experiments/thermal_weather/study.html) · [Visitor origins](reports/mobility2/visitor_origins.pdf) |
| Model comparisons and diagnostics | [Foundation model comparison](reports/foundation_comparison/foundation_comparison.pdf) · [Experiment atlas](reports/foundation_comparison/experiment_atlas.pdf) · [Attention steering](reports/attention_steering/attention_steering.pdf) · [Forecast audit](experiments/forecast_audit/audit.html) |
| Briefings | [Hospital forecasting and sensitivity bounds](briefings/hospital_forecasting_deck/hospital_forecasting_deck.pdf) · [Kickoff slides](briefings/kickoff_deck/kickoff_deck.pdf) · [Findings slides](briefings/findings_deck/findings_deck.pdf) · [PI report](briefings/pi_report/pi_report.pdf) |

## Where outputs belong

- **[papers/](papers/)** holds editable manuscripts, their publication figures and their source packages.
- **[reports/](reports/)** holds written findings and standalone study exports, including local workbooks. Use `study_report_dir(study)` for new standalone report writers.
- **[experiments/](experiments/)** holds numerical results, run logs, model outputs and component figures under stable study names. Studies with linked HTML, charts, workbooks and tables stay together so their drill-down links work.
- **[site/](site/)** is the browser edition of the project documentation and written reports. Edit the Markdown sources and run `sense-energy build-docs` to refresh it.
- **[briefings/](briefings/)** holds the project presentations and briefing report with their editable sources.

Some experiment outputs and local workbooks contain site-level records. The project’s access and sharing conditions apply. [Data governance](../doc/data_governance.md)

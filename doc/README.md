# Project documentation

The [results index](../results/README.md) leads to papers, briefings, study reports and their experiment outputs. The [research website](../results/site/index.html) brings written findings together with their tables and figures.

| Reference | Contents |
|---|---|
| [Project brief](project_brief.md) | Scope, stakeholders and success criteria |
| [Methodology](methodology.md) | Modelling, validation and metrics |
| [Data dictionary](data_dictionary.md) | Fields, units and provenance |
| [Data manifest](data_manifest.md) | Processed demand datasets |
| [Data governance](data_governance.md) | Information governance, sharing and retention |
| [External activity data](external_activity_data.md) | Public NHS activity covariates |
| [Architecture decisions](adr/) | Recorded implementation decisions |
| [Reference material](references/) | Papers, standards and external reports |

## Building the research website

Edit reference pages here and written studies in [results/reports](../results/reports/). Run `sense-energy build-docs` from the project environment to refresh [results/site](../results/site/index.html). The builder embeds tables and charts from repository-relative CSV paths and looks up named figures in the experiment outputs. The editable sources contain examples of `{{table: ...}}`, `{{chart: ...}}` and `{{figure: ...}}`.

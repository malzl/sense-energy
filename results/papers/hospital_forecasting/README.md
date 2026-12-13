# Forecasting local and shared variation in electricity import across English NHS sites

**main.pdf** is the complete revised manuscript. The introduction and discussion are in **main.tex**, the findings in **results.tex** and the methods in **methods.tex** and the included files under **revision/**.

## Build the paper

Run the build script from the repository root to regenerate **main.pdf**, **main.bbl** and **manuscript_source.zip**. It runs pdfLaTeX and BibTeX in a temporary directory. The paper uses the Charter LaTeX font package and the standard `unsrtnat` bibliography style.

~~~sh
python results/papers/hospital_forecasting/build.py
~~~

The source archive includes the five main figures and four supplementary figures as vector PDFs, aggregate source data, figure scripts and the resolved bibliography. After unpacking, two runs of `pdflatex main.tex` build the supplied manuscript offline.

## Main figures

| Figure | Vector artwork | Plotted values |
|---|---|---|
| 1. The hospital data, geography and observation windows | figures/data_atlas.pdf | revision/estate_atlas_data.csv, revision/weather_atlas_data.csv, revision/activity_atlas_data.csv |
| 2. Forecast design and a worked Sunday forecast | figures/forecast_framework.pdf | revision/framework_figure_data.csv |
| 3. Issue time, site variability and meter updates | figures/temporal_information.pdf | revision/temporal_figure_data.csv |
| 4. Issued weather and operating profiles | figures/context.pdf | context_source_data.csv |
| 5. Shared errors and trust peaks | figures/dependence.pdf | revision/spatial_summary.csv, revision/spatial_forecast_changes.csv, revision/spatial_peak_summary.csv |

The first figure links an anonymous site's weekly meter and footfall profiles. The location map represents the 77 sites with 30 circles. Sites connected by links of 12 km or less share a circle. Its area gives the site count and its centre is rounded to the nearest 10 km on each British National Grid axis. Building ratings count certificates matched by postcode. The UK weather fields and Bristol-area member series describe one ECMWF IFS open-data run, while the paired demand forecasts in Figure 2 use the TIGGE control. Both weather products are attributed in the manuscript. The peak arithmetic in Figure 2 is an illustration.

To redraw the five main figures from the supplied aggregate CSVs, run these commands from the manuscript directory in the project Python environment. The atlas source tables include the public boundary geometry and grid values.

~~~sh
python figures/make_estate_atlas.py
python figures/make_weather_atlas.py
python figures/make_activity_atlas.py --from-csv
python figures/assemble_data_atlas.py
python figures/make_framework.py
python figures/make_temporal.py --from-csv
python figures/make_context.py --from-csv
python figures/make_dependence.py
~~~

The files in **revision/** also contain the analysis programs and aggregate results. **temporal_analysis.py** constructs training-only variability groups and compares time-stamped updates against a fixed weekly profile. **weather_analysis.py** compares otherwise matched distributional forecasts within weather conditions classifiable at issue. **mobility_analysis.py** fits the operating-profile comparison in other trusts and retrieves the separate road-flow contrast. **spatial_analysis.py** tests co-exceedances on matched hospital triples and checks joint peak scenarios. These scripts run from the project environment with access to the controlled **sense-energy** forecast and meter archives. The statistical summaries in the source package contain no site identifiers or individual meter records.

## Supplementary figures

| Figure | Vector artwork | Plotted values |
|---|---|---|
| S1. Signed forecast errors and calibration | figures/residual_calibration.pdf | supplementary_figure_source_data.csv |
| S2. Worked bank-holiday example | figures/methods.pdf | figure_source_data.csv, S2 |
| S3. Model scores and matched calendar contrasts | figures/forecast_skill.pdf | figure_source_data.csv, S3 |
| S4. Holiday errors by clock hour, site and trust | figures/calendar_errors.pdf | figure_source_data.csv, S4 |

The source scripts for every figure are under **figures/**. The model scorecard uses the scheduled observations in **main/horizons/site_scores.csv** and **main/engineering/stack_scores.csv** under **results/experiments/hospital_forecast/**.

## Figure design

The manuscript uses Bitstream Charter for the title and text. Figures use Lato, with one 8 pt size at the 180 mm artwork width for panel names, axes and keys. A panel name begins with its letter in parentheses. Units sit on the axes, related traces share keys, and the captions carry study dates, sample definitions and scoring details. Install Lato to reproduce the artwork typography when redrawing plots. The supplied PDFs embed the font.

<details>
<summary>Visual references from 30 research articles</summary>

We inspected one published figure from each article. The sample was chosen for quantitative energy and policy analysis, spatial data, probabilistic forecasts and method diagrams. The notes describe the individual figures.

**Nature Energy**

| Article | Observation | Source |
|---|---|---|
| A global model of hourly space heating and cooling demand at multiple spatial scales | Temperature and load traces align on one time axis. Weekday initials identify the zoomed interval. | [Fig. 2](https://www.nature.com/articles/s41560-023-01341-5/figures/2) |
| Exploring the impact of network tariffs on household electricity expenditures using load profiles and socio-economic characteristics | Four time-of-day panels share row keys. Line patterns distinguish tariffs. | [Fig. 3](https://www.nature.com/articles/s41560-018-0105-4/figures/3) |
| Solar and battery can reduce energy costs and provide affordable outage backup for US households | An inset bivariate key identifies categories on a single county map. | [Fig. 2](https://www.nature.com/articles/s41560-025-01821-w/figures/2) |
| Shaping residential electricity demand with negative pricing | Plain arrows trace the pricing mechanism. Long labels inside the boxes occupy much of the diagram. | [Fig. 1](https://www.nature.com/articles/s41560-025-01901-x/figures/1) |
| Challenges resulting from urban density and climate change for the EU energy transition | Four city profiles sit on a common map, with dates and percentages beside the traces. | [Fig. 3](https://www.nature.com/articles/s41560-023-01232-9/figures/3) |
| Charging infrastructure access and operation to reduce the grid impacts of deep electric vehicle adoption | Ten hourly load profiles share scales and one key. | [Fig. 2](https://www.nature.com/articles/s41560-022-01105-7/figures/2) |
| A multi-country meta-analysis on the role of behavioural change in reducing energy consumption and CO2 emissions in residential buildings | A black point gives each estimate, a thin line its interval, and a direct label the mean. | [Fig. 2](https://www.nature.com/articles/s41560-021-00866-x/figures/2) |
| The comfort rebound from heat pumps and impact on household cooling behaviour and energy security | The boxplots retain the same two colours across years and cooling categories. | [Fig. 2](https://www.nature.com/articles/s41560-025-01845-2/figures/2) |
| Climate change impacts on planned supply–demand match in global wind and solar energy systems | Colour identifies periods and line pattern distinguishes supply from demand. | [Fig. 1](https://www.nature.com/articles/s41560-023-01304-w/figures/1) |
| Exploring the distributional implications of targeted residential electrification in California | Three state maps share a horizontal scale. A separate key serves the three plots beneath. | [Fig. 3](https://www.nature.com/articles/s41560-026-02155-x/figures/3) |

**Nature Communications**

| Article | Observation | Source |
|---|---|---|
| Data-driven load profiles and the dynamics of residential electricity consumption | Paired load profiles share outer axis labels and one seasonal key per row. | [Fig. 1](https://www.nature.com/articles/s41467-022-31942-9#Fig1) |
| Unveiling hidden energy poverty using the energy equity gap | Labels at the ends of two intersecting axes define four directly named quadrants. | [Fig. 1](https://www.nature.com/articles/s41467-022-30146-5#Fig1) |
| Probabilistic day-ahead forecasting of system-level renewable energy and electricity demand | A central trace and a grey uncertainty band repeat across utilities and demand zones. | [Fig. 1](https://www.nature.com/articles/s41467-026-69015-w#Fig1) |
| Electricity load forecasting under extreme heat and cold waves | Miniature inputs and outputs illustrate the stages. Nested boxes and explanatory phrases add another reading layer. | [Fig. 2](https://www.nature.com/articles/s41467-026-77014-0#Fig2) |
| Impacts of climate change, population growth, and power sector decarbonization on urban building energy use | Four scenarios share a map extent and colour scale. The caption identifies the scenarios. | [Fig. 1](https://www.nature.com/articles/s41467-023-41458-5#Fig1) |
| Spatiotemporal distribution of power outages with climate events and social vulnerability in the USA | Counts sit at the branches of a cohort diagram. Colour identifies the final analysis groups. | [Fig. 1](https://www.nature.com/articles/s41467-023-38084-6#Fig1) |
| How grid reinforcement costs differ by the income of electric vehicle users | One verb phrase identifies each of eight steps. Arrows mark the parallel operations. | [Fig. 1](https://www.nature.com/articles/s41467-024-53644-0#Fig1) |
| Designing a sector-coupled European energy system robust to 60 years of historical weather data | Six relationship plots beneath an annual time series share a scale and label coefficients at the marks. | [Fig. 1](https://www.nature.com/articles/s41467-024-54853-3#Fig1) |
| Estimation of energy efficiency of heat pumps in residential buildings using real operation data | One horizontal key serves four sets of stacked bars. Sample sizes sit with the temperature bins. | [Fig. 2](https://www.nature.com/articles/s41467-025-58014-y#Fig2) |
| Assessing demographic vulnerability and weather impacts on utility disconnections in California | Aligned annual and monthly traces share a vertical range, line styles and one key. | [Fig. 1](https://www.nature.com/articles/s41467-024-53913-y#Fig1) |

**Nature Machine Intelligence**

| Article | Observation | Source |
|---|---|---|
| Enhanced spatio-temporal electric load forecasts using less data with active deep learning | Example input profiles lead to a single observed-versus-forecast trace. | [Fig. 2](https://www.nature.com/articles/s42256-022-00552-x#Fig2) |
| Interpretable weather forecasting for worldwide stations with a unified deep model | Aligned station traces illustrate temporal aggregation. Labels sit beside the operations. | [Fig. 2](https://www.nature.com/articles/s42256-023-00667-9#Fig2) |
| Physically constrained generative adversarial networks for improving precipitation fields from Earth system models | Four world maps share a diverging scale. Only the last line plot needs the model key. | [Fig. 2](https://www.nature.com/articles/s42256-022-00540-1#Fig2) |
| Regional climate risk assessment from climate models using probabilistic machine learning | The same three model colours link storm tracks, distributions and counts. | [Fig. 2](https://www.nature.com/articles/s42256-026-01308-7#Fig2) |
| Learning the coupled dynamics of global climate modes | A lead-time curve sits beside a season-by-lead heatmap. A black line denotes observations. | [Fig. 2](https://www.nature.com/articles/s42256-026-01245-5#Fig2) |
| Fast, scale-adaptive and uncertainty-aware downscaling of Earth system model fields with generative machine learning | Eight maps share a projection and a precipitation scale printed once below the grid. | [Fig. 2](https://www.nature.com/articles/s42256-025-00980-5#Fig2) |
| Forecasting SARS-CoV-2 transmission and clinical risk at small spatial scales by the application of machine learning architectures to syndromic surveillance data | Monochrome arrows and equal-weight labels connect layers. Repeated modules occupy much of the figure. | [Fig. 2](https://www.nature.com/articles/s42256-022-00538-9#Fig2) |
| A semantic-enhanced multi-modal remote sensing foundation model for Earth observation | Column headings identify models once. Dashed rectangles mark the same region across images. | [Fig. 2](https://www.nature.com/articles/s42256-025-01078-8#Fig2) |
| Interpretable attribution of decision-relevant uncertainty in AI | Short regular-weight headings accompany bold panel letters. The paired estimates share a key. | [Fig. 2](https://www.nature.com/articles/s42256-026-01340-7#Fig2) |
| Causal chambers as a real-world physical testbed for AI methodology | Short labels beside leader lines identify parts of the apparatus in the drawings. | [Fig. 2](https://www.nature.com/articles/s42256-024-00964-x#Fig2) |

</details>

## Author review

The byline, affiliations, correspondence, author contributions, funding, competing interests and a public code-release identifier require confirmation before submission.

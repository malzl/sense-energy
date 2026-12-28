# Forecasting electricity demand across English hospitals under varying weather and activity conditions

Select **pdfLaTeX** in Overleaf. The two documents compile independently.

- Select **main.tex** as the main document to build the article.
- Select **supplements.tex** as the main document to build the supplementary materials. Return to **main.tex** to build the article again.

Each file contains its own preamble, text, table contents and figure captions. The figure panels are in **figures/**. BibTeX reads **references.bib** with **naturemagnourl.bst**. Four aggregate CSV files accompany the supplementary materials.

References within each document update automatically. If display items change order, update the display numbers near the top of both files and compile each document. A warning identifies any label whose number has changed.

**supplementary_data_2.csv** gives the daily-issue benchmark for all sites and each clinical service group. Each row summarises one method and one lead window. Columns ending in `_pct` report percentages, and `lo95` and `hi95` are pointwise 95% confidence limits in the same units. The site CRPS quartiles describe variation between sites. The event rate is the observed percentage of cases above each site's historical 95th percentile. The threshold-weighted score covers the same observations as the ordinary CRPS.

**supplementary_data_3.csv** compares forecasts with different inputs at the same sites, issues and leads. The column `reference` identifies the baseline and `run` identifies the comparison. The signed difference equals the comparison CRPS minus the reference CRPS in percentage points, calculated before rounding. Negative values favour the additional inputs. `sites_improved` counts sites with a strictly lower score. The limits are pointwise 95% confidence intervals from 3,999 common draws of weights on 14-day blocks of issue dates. We omit intervals for the shorter visit panel with five blocks.

Supplementary Data 2 and 3 include TimeXer. In Data 2, the eleven forecasts in Table 1 include the fixed-order SARIMA labelled `cpu_sarima`. The additional `sarima` series is the sensitivity analysis with the order selected on validation. In Data 3, `timexer_history`, `timexer_calendar`, `timexer_temperature` and `timexer_solar` form successive comparisons. Tables 2 and 3 cover calendar inputs and local temperature. Supplementary Table 14 covers irradiance and additional inputs, including the separate visit study.

The main panel covers 77 sites from April 2025 to May 2026. A separate visit panel covers 31 sites in November and December 2024. The rows for `day_1_weekday`, `day_1_weekend` and `day_1_bank_holiday` group the first 24 forecast hours by target date and report CRPS only. The other windows report CRPS, mean absolute error (MAE) of the forecast median, coverage and interval width. The weekly score weights all eligible half-hours within each site, then weights sites equally.

The main LightGBM reference `cpu_control` includes the calendar and temperature. The joint comparison adds six air pollutants, grass and birch pollen and trust bed returns. The traffic check assumes fast delivery of archived counts and is retrospective. The visit references `cpu_visit` and `visit` use the calendar and temperature without access to visit counts. The rows labelled `cpu_visits` and `visits` add the released counts to LightGBM and Chronos-3 Large respectively.

For Chronos-3 Large, the comparison from `flag` to `temperature` adds the ECMWF control forecast to meter history and the bank holiday indicator. Rows with `normal` in either forecast column describe the supplementary sensitivity check using a seasonal average at the same lead.

**supplementary_data_4.csv** compares the 26 northernmost with the 26 southernmost sites by postcode latitude, June 2023 to May 2025. The groups describe the sample. Positive differences indicate a higher mean in the northern third. The weather summaries cover all 711 non-holiday dates without clock changes. The power and peak summaries use complete ordinary weekdays. The overnight ratio compares 00:00–05:00 with 08:00–18:00. The weekend reduction compares daytime power with ordinary weekdays. Winter excess compares December–February with June–August. Morning peaks fall between 08:00 and noon. Percentage differences are in percentage points.

The stages give observed means, standardisation to the same daily weather, standardisation to the same clinical mix, and both adjustments together. The CERRA check substitutes higher-resolution temperature and humidity for the ERA5 equivalents. The matched-date check averages over 60 complete weekdays shared by all sites, keeping the weather fits from the full period. The 95% limits reweight trusts in 3,999 draws. The omission columns give the number and range of estimable comparisons when leaving out one trust at a time. One omission leaves a clinical group empty in the northern third.

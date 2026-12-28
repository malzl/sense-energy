# Figure 1 · How we study electricity demand from the grid

> **22 December 2026.** The figure agent has received direct feedback on the framework. The notes below document an earlier proof.

**Previous brief, 21 December 2026.** This replaces the earlier instructions for page 3. The framework is provisional. The full-day forecasting question is settled. The final model list and the weather scenario are open. [Figure 2 can proceed now](../README.md).

Start with the **original Figure 1 on page 3** of the [full article](../../revision/main.pdf). Use the [first proof](figure1/proof/page3.pdf) as a source of reusable pieces. Preserve it separately. The new page should answer five questions in order. **Which data? When? What does a forecast look like? How do we compare forecasts? What could we explore with them?**

Keep the original two-column top row, wide central trace and lower method area. Give **d** the space it needs. **e** can be smaller or detachable. Preserve the letter style, quiet colours, line weights and original print sizes. No title above each panel, prose inside boxes or extra legend for every row. Do not write a caption or replace panels in the active manuscript.

## a · People should recognise the sites and the data

Keep the original three rows of symbols, one symbol per clinical site. Carry their visual identity through Figure 2 and later comparisons. Use **84 meters at 77 clinical sites in 18 NHS trusts**, across six English regions. Retain **11 acute hospitals**, **26 other inpatient sites** and **40 other clinical sites**. The meter count and site count have different denominators. Each half-hourly site total sums the retained meters at that site.

Restore the short inventory underneath. The following is proposed artwork copy. Abbreviate the right column first if space is tight.

| Label | Detail |
|---|---|
| Electricity demand from the grid | Half-hourly meter readings, 84 meters |
| Buildings and energy systems | Floor area, heating, on-site generation and connection capacity |
| Calendar variables | Time of day, weekday and bank holidays |
| Weather forecasts | Air temperature at 2 m, solar irradiance, precipitation, wind and humidity |
| Visitation data | Daily footfall estimates from mobile phones, 23 sites in 2024 |

Use **Buildings and energy systems** for ERIC. It names the measures used here. If spending or costs later enter the analysis, revisit the label. Use **air temperature at 2 m**, distinct from ground surface temperature. Keep the provider, archive, control run, interpolation and forecast issue conventions in the source table and caption notes. Make SENSE's restricted access clear in the accompanying text. Demand from the grid excludes electricity generated and consumed on site.

If space permits, give one secondary line to **Hospital activity** (quarterly bed availability and use by trust) and **Air quality** (local pollution and pollen forecasts). Identify these as additional records. Prioritise the five main rows. Candidate data sources and tested model inputs are different lists. Keep actual input comparisons in **d**. The [source inventory](inventory.pdf) documents the previous benchmark and is a reference for the writer, not final panel copy.

## b · Put the sources on one calendar

Retain the original proportional date axis, estimation, validation and test bands, and short vertical ticks for weekday bank holidays. Keep the initial meter history before fitting. Remove the blue 672, 8,192 and 32,768 context bars. Replace them with source coverage, vertically aligned with **a** where possible. Label 2024 footfall directly. Remove the previous proof's pointers to panels whose dates have changed.

| Row | What the bar means |
|---|---|
| Meter readings | 7 Dec 2022–8 May 2026. Earlier readings provide history. Estimation 1 Jun 2023–30 Mar 2025, validation 1 Apr–30 May 2025, test 1 Jun 2025–8 May 2026. |
| Buildings and energy systems | Three adjacent financial years, Apr 2023–Mar 2024, Apr 2024–Mar 2025 and Apr 2025–Mar 2026. These are periods described by returns. The respective release dates were 19 Dec 2024, 16 Oct 2025 and 15 Oct 2026. |
| Calendar variables | Full record. Keep the original holiday ticks, with 22 earlier and seven test holidays under the paper's analysis rule. |
| Weather forecasts | The core temperature archive spans the meter record. If showing incoming solar irradiance or the full ensemble separately, mark the shorter archive and gaps. Downward solar forecasts from the 00 UTC open ensemble start on 6 Mar 2024. |
| Visitation data | Jan–Dec 2024 only. This bar ends before the main test starts. |
| Optional context | Use only if also shown in **a**. The local air pollution series covers target dates 25 May 2024–8 May 2026. Pollen covers 2 Mar–1 Sep in 2024 and 2025. Show quarterly bed data at trust resolution and keep the two sources distinct. |

Coverage describes the observation or forecast period. It does not imply all sites reported in every interval or that an annual return was known at forecast issue. Use the original [period code](../../../../../papers/clinical_forecasting/focused/figure_code/meta_framework_b.py), [cohort](../../cohort.json), [case table](../../support.csv), [estate releases](../../estate_coverage.csv), [weather coverage](../../weather_fields.csv), [beds](../../beds.md), [air quality](../../air/README.md) and [pollen](../../pollen/README.md). The last complete summer is **2025**.

## c · One real forecast, seven days

Bring back the original [history and forecast panel](../../../../../papers/clinical_forecasting/focused/figure_code/meta_framework_c.py). Extend the fan in time. Move the previous proof's [linked fortnight](figure1/fig1c_fortnight.py) to Figure 3.

**Checked example.** Use the same anonymous inpatient site as in the original illustration. Choose the cached 16:30 local issue nearest the original 8 October issue, **Monday 6 October 2025**. The model is Chronos-3 Large using this site's meter history alone. Show several days of actual readings before issue, the 7.5-hour gap to midnight and a single forecast covering **Tuesday 7 through Monday 13 October**. The observation trace is complete for the 96 preceding half-hours and the 336 target half-hours. There is no clock change. Use one forecast origin throughout.

- Put the issue rule at 16:30. The final available reading covers 16:00–16:30. Mark later observations as revealed afterwards. Show all seven dates. Avoid filling the gap with a forecast that was not retained.
- Use days 1–7 for the calendar-day fan. If showing elapsed lead, place **24, 48, 72, 96, 120, 144 and 168 h** at the corresponding 16:30 instants. The seven calendar days span 168 hours but start 7.5 hours after issue and end 175.5 hours after issue. Do not label the rightmost midnight +168 h.
- Keep the original quantile key. Use a black observed line and a distinct blue dashed median plus central 50% and 80% intervals. Keep the fan visible at print size. Label the axis **Grid demand (kWh per half-hour)**. Use kW only after multiplying every half-hour value and quantile by two. Keep all 103 native quantiles available internally. Avoid suggesting that each half-hour has only five possible values.
- Keep the example distinct from the manuscript benchmark at days 1, 2, 7 and 14. It demonstrates a continuous trajectory from one issue. The daily 1–7 evaluation and any wider covariate sweep remain to be settled. Do not stitch seven daily reforecasts or use the next day's observed weather.

**How to recover the checked example locally.** [The existing input script](../../../../../../code/scripts/hospital_profiles/framework_inputs.py) identifies the original case by matching the frozen fan. Reuse its in-memory site index, or match the first 48 observations of [the original example](forecast_example.csv) for 6 October to the panel. Keep identifiers private. The old CSV contains a one-day forecast only.

1. Use [native_aggregates.sample(8)](../../../../../../code/scripts/hospital_profiles/native_aggregates.py). Select the row for that site and the specified issue, retaining the original zero-based row index. Read the corresponding 64-row chunk under `profiles/native/private/step8`. The filename is the chunk's first row padded to six digits, followed by `.npz`. Check the stored pair of keys against the case, as in [native_scores.collect](../../../../../../code/scripts/hospital_profiles/native_scores.py).
2. Use `slots` for that row, which has **336 × 103** finite, ordered forecasts. The stored array already omits the 15 intervals before midnight. Use `quantiles` to locate 0.10, 0.25, 0.50, 0.75 and 0.90. The `agg` array holds different daily targets.
3. Align observations with the local clock in the original panel from the case's first target index through 335 intervals later. Draw each value at its interval midpoint. Export no site or trust identifiers, raw panel or private cache.

## d · Compare information and models, then verify the forecasts

Keep the grouped model names from [the original panel d](../../../../../papers/clinical_forecasting/focused/figure_code/meta_framework_d.py). Remove the predictor dots and the replacement square matrix in the first proof. Give the panel two readings.

**Models.** Keep compact groups for reference forecasts, statistical methods (seasonal ARIMA, LEAR and kernel density), pooled LightGBM, and pretrained Chronos-2 and Chronos-3 Base and Large. Show ridge regression where applicable. Distinguish fitting on earlier hospital records from giving a pretrained model meter history at issue. Use model families here and reserve variants and context lengths for the benchmark table.

**Information.** Show an ordered comparison from a site's own history, through calendar and local weather forecasts, to earlier visits and spatial information. A small sequence of actual data marks can do this better than a table of inputs. Consider a meter trace, a holiday mark with a weather trajectory, daily footfall steps and neighbouring sites connected to a target by past errors. Keep the visits and spatial comparisons visibly separate. Models did not all receive every input.

- The main day-ahead test compares history, bank holidays, typical seasonal temperatures and daily temperature forecasts on matched targets. Other weather variables in **a** describe available records.
- Visits used a separate 2024 LightGBM exercise, with counts two and seven days before the target, at 31 sites in 15 trusts including the 23 linked study sites. Estimation and validation excluded the assessed trust. This does not establish a general held-out-site test for all models.
- Spatial comparisons used earlier readings and errors at other sites, with distance or earlier error correlation informing the weights. Sites and trusts are different units. Refer to [supplementary methods](../../revision/supplements.tex) before labelling any comparison “other trusts”.

**Verification belongs here.** Move the useful distribution-and-observation sketch from the original **e** into **d**, or show a compact scored interval from **c**. Distinguish the median from the observed value. Explain CRPS visually as the score for the whole predictive distribution at each half-hour. Lower is better. Pair it with interval coverage and width. A simple interval with an observed point conveys coverage. In the caption notes, give the full term *continuous ranked probability score*. The current benchmark uses 13 scoring levels, averages over available half-hours, divides by each site's mean grid demand during estimation and weights sites equally. A single illustrated week cannot establish calibration. Keep peak aggregation and the former single-day score strip for later material.

## e · Reserve space for weather scenarios

This panel is open. Please propose one or two visual treatments in the proof notes. A useful starting point is a comparison between a baseline forecast and a plausible hotter, sunnier sequence at the same hospital and calendar date. Show which weather inputs change, what is held fixed and where the predicted half-hourly profile might change. A second possibility is to compare changes in afternoon demand across floor-area groups if that analysis becomes defensible.

For now, use a detachable layout reservation in the working proof. No invented curves, numerical results, causal effects, resilience rankings or publication-facing placeholder. The [climate context](../../climate/README.md) gives seasonal averages. These do not supply joint hourly heat and irradiance paths. Keep a clean a–d option if the analysis is not ready.

Return code, vector panels, a print-size page proof and a short record of the dates, samples, quantiles and input assumptions. Preserve the active article, figure numbers and captions. The manuscript writer will expand SENSE, ERIC and ECMWF where applicable after reviewing the proof. Follow the [shared delivery and credit instructions](../README.md).

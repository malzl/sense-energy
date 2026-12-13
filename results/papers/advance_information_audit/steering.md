# How much does Chronos-3 learn from a calendar indicator?

**Independent audit of H3 and H5 · 13 December 2026 · restricted working copy**

Keep the holiday forecast comparison. Revise the claim that a single historical example teaches the model how much a hospital’s import falls. **The numerical scale of the future indicator changes sharply when the first positive label enters the context.** The current evidence also argues for keeping the residual steering experiment in the supplement. Its particular text instruction improved average signed bias but worsened forecast accuracy. This experiment supplies a residual estimate derived from the same meter and calendar data. An independent record of a planned disruption would test a different question.

This appendix uses the [v2 protocol](../../experiments/hospital_forecast_v2/protocol.html), [deviation log](../../experiments/hospital_forecast_v2/deviations.html), [paper results](../advance_information_ncomms/results.tex#L24-L36) and frozen v2 predictions. All new checks here are exploratory. Changes are percentage points of site-scaled weighted interval score (WIS), with lower better. Following the event estimand, average observed slots within each site-day, sites within each date and then dates equally. The comparisons below combine the earlier and development dates unless stated otherwise.

## The model sees partially labelled holidays

[The dose calculation](../../../code/scripts/hospital_forecast_v2/advance.py#L116-L145) counts a holiday only if all 48 labels lie inside the context. [The actual inputs](../../../code/scripts/hospital_forecast_v2/foundation.py#L73-L96) contain **every available flagged slot**. On Boxing Day the model has read Christmas through the slot labelled 16:00, giving 33 past positive labels. Its future input also labels the rest of Christmas before the target day. The three dates classified as improving despite no historical example all have this partial history. Rebuilding the input counts changes the table.

| History and labels | Past positive slots | Scored site-days | Dates | Dates improved | Flag minus history alone |
|---|---:|---:|---:|---:|---:|
| 672 | 0 | 1,200 | 16 | 0 | +27.449 |
| 672 | 33 | 229 | 3 | 3 | −1.133 |
| 672 | 48 | 439 | 6 | 6 | −3.082 |
| 672 | Any | 941 | 13 | 13 | −3.055 |
| Up to 8,192 | Exactly 48 | 259 | 4 | 4 | −5.998 |
| Up to 32,768 | 0 | 32 | 1 | 0 | +34.729 |
| Up to 32,768 | Any | 2,109 | 29 | 29 | −6.579 |
| Up to 32,768, labels in last 672 only | 0 | 1,200 | 16 | 0 | +31.778 |
| Up to 32,768, labels in last 672 only | Any | 941 | 13 | 10 | −1.234 |

Rows overlap. At 8,192, 229 of the 488 cases reported as having one complete holiday also include partial exposure. At 32,768 the 32 cases with zero prior labels are all on 7 April 2023, a date that also includes sites with earlier labels. That subgroup has only one event and cannot support an interval across independent events. None of these counts establishes that the corresponding meter observations were all original. Record observed and filled slots separately in the replication.

* **History actually read.** Of 2,141 scored holiday cases, 1,110 (51.8%) have fewer than 32,768 slots. All 1,110 are among the 1,625 earlier cases (68.3%). Of these, 455 begin later than the panel start because of the site’s first reading. Just 515 early cases and all 516 development cases reach 32,768. Report the cap separately from realised context. The first 18 of 22 earlier dates (1,335 scored cases) precede the [declared 15 January 2025 training cutoff](https://huggingface.co/amazon/chronos-3-large). This does not demonstrate overlap. Only four early dates are post-cutoff.
* **Masking.** Removing labels older than 672 slots worsened 28 of 29 date means and tied on 2 January 2023, when no older label was present. All 106 cases without older labels had exactly zero loss difference. The [summary](../../experiments/hospital_forecast_v2/advance/contrasts.csv) counts strict improvements. Zero improvements does not imply 29 deteriorations. State the [dose analysis](../../experiments/hospital_forecast_v2/advance/labelled_dose.csv) was added after the interaction results.

## Why normalization matters

V2 fixes the previous context-upsample confound. [The runner](../../../code/scripts/hospital_forecast_v2/foundation.py#L126-L151) disables sign averaging, cross-learning, trend differencing and upsampling. In Chronos 3.0.0, [InstanceNorm](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos3/layers.py#L40-L79) standardizes each row by the context mean and standard deviation and applies the inverse hyperbolic sine. [The model](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos3/model.py#L310-L329) uses those context statistics for future values. The code substitutes a scale of 0.00001 on a constant row.

For a zero/one flag with positive context share \(p>0\) and both classes present, a future one becomes \(\operatorname{asinh}\sqrt{(1-p)/p}\). With no earlier ones it becomes \(\operatorname{asinh}(100000)\). I called the installed layer directly on synthetic covariates.

| Past positive slots out of 672 | Future flag encoded as 1 | Same binary information encoded as 0.0001 for positive slots throughout |
|---|---:|---:|
| 0 | 12.2061 | 2.9982 |
| 33 | 2.1875 | 2.1875 |
| 48 | 1.9943 | 1.9943 |

The conditional pattern is consistent with both historical matching and a response to an extreme numerical input. A deletion experiment changes which historical outcomes are marked, the prevalence of positive labels, and the transformed size of the next positive label. The zero-label group also contains different holiday types. Neither a generic understanding of holidays nor the absence of such a prior follows from these scores.

**Stronger control.** The [companion encoding experiment](encoding.py) changes polarity and magnitude on the same zero-history cases. For cases with genuine historical labels, additionally move the prior masks onto same-weekday, season-matched ordinary days within each input window. Preserve the number of labelled slots, clock positions, recent versus older occurrence, future flags and missingness profile. Repeat with several fixed shifts. Keep prior holiday outcomes at their original timestamps. A gain of correct over matched false labels would support a contribution from the alignment of labels with historical outcomes. Compare the unit-scale and small-scale arms to history alone before using a new holiday flag at sites with no labelled history.

## Steering audit

The [prior calculation](../../../code/scripts/hospital_forecast_v2/steering.py#L122-L185) uses the median signed residual of calendar model B between 08:00 and 18:00, divided by the pre-issue weekly level. Earlier same-day-of-issue residuals are truncated at the last available slot. The site estimate gets weight \(n/(n+3)\), the pooled estimate first shrinks toward zero and gets the balance. Eligibility requires three previous dates across the panel. Among 1,773 applied holiday cases, 41 have fewer than three usable local holiday residuals, including one with none. The pooled estimate weights each available site-event equally. The evaluation gives each date equal weight. For a transfer claim, fit the pooled component without the recipient trust.

I reproduced the stored holiday prior, the complete shifted quantile array C and all 3,258 statement hashes. The library’s position row selects steps 31–50 inclusive, corresponding to the intended 20 half-hours, for every statement. B via the dataframe interface changed WIS by +0.000775 across the 1,770 scored applied cases. The change was 0 at full history and +0.001006 on shorter histories. Use these numbers or say “about 0.001 points”. The [logged replay](../../experiments/hospital_forecast_v2/steering/summary.json) shows individual quantiles can change by up to 7.01% of weekly level with different batching. The paired E minus replayed B result remains +0.333.

| Change relative to B | Applied cases, 26 dates and 1,770 scored site-days | All 29 holidays with fallback, 2,141 scored site-days |
|---|---:|---:|
| C, add the shift directly | +0.087 [−0.129, +0.279] | +0.069 [−0.121, +0.234] |
| D, supply numerical inputs | +0.445 [+0.023, +1.395] | +0.388 [+0.018, +1.269] |
| E, supply structured text | +0.334 [+0.181, +0.532] | +0.273 [+0.140, +0.453] |

[Archived contrasts](../../experiments/hospital_forecast_v2/steering/contrasts.csv) use 3,999 holiday-period draws. The applied cohort contains 17 periods. The headline deployment comparison should include fallback. The applied subgroup measures performance when a correction is attempted. Three of the 1,773 attempted cases have no scorable target and a further five lack observations in the specified band.

**D and E do not isolate language.** D supplies ongoing numerical histories of window indicators and shifts as ratios of weekly level. E adds a current event statement and a tagged position row that [bypasses normalization](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos3/model.py#L613-L624). D has 77 scored cases with an empty prior window history, 76 on the first application date. Omitting that first date reduces D minus B to +0.051. E encodes direction and an approximate magnitude relative to context range. Of 1,773 holiday statements, 408 have ratios below 0.01 and 144 below 0.005. The [formatting rule](../../../code/scripts/hospital_forecast_v2/steering.py#L220-L250) produces a median absolute relative height error of 8.3%, with 381 over 20%. The default [translator instructions](https://github.com/amazon-science/chronos-forecasting/blob/v3.0.0/src/chronos/chronos3/text/prompts/v1/system.md#L292-L304) include additional small-effect rules. Describe this as deterministic, hand-constructed conditioning. The [release example](https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language) already uses historical Easter load information.

**What E did.** Mean [daytime signed bias](../../experiments/hospital_forecast_v2/steering/arms.csv) moved from +2.817% to +0.009%. WIS deteriorated by 0.652 points inside the band and 0.079 outside it. The average change of the 20 forecast medians had the requested sign in 81.2% of attempted cases. Only 38 shifts were positive. These figures cannot separate response to event location, typical direction and specific magnitude. Test a marker alone, a fixed pooled magnitude, a sign reversal, and a magnitude shuffled among compatible sites, all on the same cases. Compare E with a same-height direct shift using its rounded numerical payload. A reduction in aggregate signed error can mask deterioration at individual sites.

### The placebo uses later observations

[Arm F joins by the future holiday anchor](../../../code/scripts/hospital_forecast_v2/steering.py#L169-L184) on dates seven days earlier. Before Easter Monday this can import information from Good Friday. Before Boxing Day it can import Christmas Day. Rebuilding the priors with the actual placebo cutoff changes 527 candidate shifts over seven dates, affects 403 of 1,485 applied forecasts and changes 19 gate decisions. The shift is also converted using the placebo day’s context range and weekly level, so the wording can change.

Exclude affected dates as a sensitivity. The remaining 1,082 applied site-days across 16 dates give **F minus B +0.627 [0.193, 1.201]** versus +0.572 in the original comparison. This sensitivity leaves the holiday arms untouched. For the definitive control, compute each prior from events and slots available at the placebo’s own issue, then regenerate F including cases that newly pass the gate. Retain all placebo dates by falling back to B and explicitly identify exclusions where the date one week earlier was itself a holiday.

### Can steering help as a weak prior?

I tested averaging the corresponding quantiles of B and either C or E. Before each date, choose a single weight for the correction from 0, 0.25, 0.5, 0.75 or 1 to minimize mean WIS on fully elapsed earlier dates, excluding the current holiday period. Default to B until three earlier periods contribute. On the 26 applied dates the selected weight on E was 0.25 on 22 dates and zero on four. The change was **−0.0105 points [−0.0295, +0.0064]**. For C it was 0.5 on 23 dates and zero on three, giving **−0.0458 [−0.1019, +0.0035]**. These retrospective intervals resample realised date scores with the historical choices fixed. Neither comparison establishes a gain. This is a quantile average, distinct from mixing CDFs.

For the next test, prioritise forecasts with an independently logged change such as a scheduled generator outage. Capture notification, expected dispatch, planned timing and revisions as of issue, and verify independently. Compare the same extra kWh per half-hour as direct adjustment, a numerical covariate and a structured statement. Preserve an unaltered forecast for cancellations or uncertain events. Use pre-issue records to specify scenario probabilities. The current text results concern one residual rule and cannot answer whether new operational information is valuable.

## Reproduce the checks

[steering_checks.py](steering_checks.py) reads local archives and prints only aggregate diagnostics. It requires the replay environment with Chronos 3.0.0. No weights, GPU or remote translator are used. From the repository root run

```bash
/home/malzn/fm-envs/chronos3/bin/python -B results/papers/advance_information_audit/steering_checks.py
```

# Second review of the SENSE forecasting study

13 December 2026 · Internal research note

[Results and Methods](../advance_information_revision/main.pdf) · [Outline](../advance_information_revision/outline.md) · [Original draft](../advance_information_ncomms/main.pdf)

## The contribution of the paper

**When does a calendar improve a forecast which already uses nearly two years of meter readings?** The answer has three parts. The largest gains occur on bank holidays. Sites with a more pronounced reduction at weekends tend to benefit more. When the history contains no previous holiday, the way the model represents the calendar can reverse the result. The last observation gives the paper an empirical question that also matters outside hospital forecasting.

The [comparison of forecast methods by Taylor and colleagues](https://users.ox.ac.uk/~mast0315/CompareUnivLoad.pdf) and the [Applied Energy review by Haben, Arora and colleagues](https://arxiv.org/abs/2106.00006) provide a useful order for the exposition. Establish the forecast time, the unit of observation and the benchmark before introducing extra information. The work of Arora and Taylor on [smart meter densities](https://users.ox.ac.uk/~mast0315/CKDSmartMeter.pdf) and [special days](https://arxiv.org/abs/1803.09590) motivates the conditional density comparison and the analysis of individual holidays. The [Nature Communications format](https://www.nature.com/documents/ncomms-formatting-instructions.pdf) allows the main Results to precede the detail of model estimation.

The broad claim that calendar inputs can improve pretrained forecasts is already in the literature. [Kreusel and colleagues](https://arxiv.org/abs/2610.13676) compared seven representations across four models and nine datasets. For *Nature Communications*, the strongest further evidence would distinguish a response to an unusual numerical input from a response to the correspondence between earlier event dates and observed imports, then replicate that distinction in a separate population. The current data already support a focused *Applied Energy* paper on forecast accuracy across clinical sites. The results describe imports from metered supplies. They do not measure changes in electricity use caused by holidays, avoided costs or the consequences of action by hospital staff.

## What changed after the second review

| Evidence | Implication for the paper |
|---|---|
| [Independent benchmark](benchmark.md) | All 57 available WIS entries and all 18 day ahead CRPS entries in Table 1 reproduced from the archived forecasts. Chronos-3 Large beat the refitted LightGBM at all 77 sites and ranked first among the 18 forecasts at 55 sites. Figure 2 uses LightGBM fitted once, which the caption now makes explicit. |
| [Holiday dates](holiday_dates.csv) and [uncertainty](holiday_sensitivity.csv) | The mean improvement was 6.56 points on 22 dates in 15 periods. Scaling by the previous 12 weeks gave 6.40 points. The calendar improved 14 periods (secondary two-sided sign test, P = 0.00098). Using it only on the seven later holidays reduced WIS by 0.082 points over the 340 test dates. Report both the conditional and overall gains. |
| [Earlier holiday observations](flag_exposure.csv) | At 16:30 on Christmas Day, the model already had 33 labelled half-hours for the forecast for 26 December. The former count of complete holidays missed 229 site-days on three dates. The revised Figure 3c counts every labelled half-hour. All other panels retain the original artwork. |
| [Prediction across trusts and time](holiday_transfer.csv) | In the comparison with common dates, the weekend reduction reduced mean squared error from 152.65 to 118.78 (15 of 18 trusts). With estimation on earlier dates and assessment on seven later dates, the change was 86.68 to 83.95 (9 of 18). Repeated estimation using only earlier completed periods from 2024 onwards gave a 19.5% reduction across 20 dates. These are errors in the predicted improvement in WIS. The regression supplied little extra benefit as a rule for choosing a forecast. |
| [Temperature, visits and peak warnings](operations.md) | At seven reviews per day, missed events fell from 1,204 to 1,180 with temperature. At a fixed total chosen from the realised event count, they fell from 767 to 666. Neither number establishes a benefit at an actual NHS review capacity. The 31 sites with visit counts describe a separate two-month comparison. |
| [Simultaneous peaks](hierarchy.md) | Across 1,924 days with complete observations for a trust, historical ranks of errors reduced peak WIS from 11.49% to 9.59% with temperature. Coverage of the central 80% interval was 73.3%. Only participating sites contribute. A comparison with directly forecast aggregate imports is still needed before the paper can support a claim about hierarchical forecast reconciliation. |

The earlier comparison was specified before the corresponding Chronos-3 forecasts were produced. Those dates also contributed to site selection, the denominator of the score and estimation of other models. The original introduction says the dates played no part in development. Narrow this statement when the introduction is next revised. The original manuscript, abstract and introduction remain unchanged in this iteration.

## What the numerical experiment establishes

I repeated seven forecasts with Chronos-3 Large for the same 12 sites per date on 16 bank holidays, with 73 distinct sites across dates. In each case the preceding fortnight contained no holiday. The [date means](encoding_dates.csv) give a WIS of 16.00% for meter readings alone, 44.01% for a holiday value of +1 and 15.60% for −1. The [paired difference](contrasts.csv) between −1 and meter readings alone was −0.40 points [−1.05, 0.31]. Reducing the positive value to match the transformed scale of a single previous holiday lowered the score by 26.63 points [25.35, 27.87] relative to +1. These comparisons isolate numerical sensitivity on selected dates. They do not establish which representation should be used elsewhere.

The [steering analysis](steering.md) also distinguishes the expected adjustment from the way it is supplied. The text instruction reduced mean daytime bias from 2.82% to 0.01% but increased daily WIS by 0.33 points [0.18, 0.53]. The adjustment came from earlier forecast errors. The comparison one week before each holiday used later information in 403 of 1,485 adjusted forecasts and was excluded from the manuscript. A numeric estimate of event size has precedent in [work on event covariates by Alipour and colleagues](https://www.amazon.science/publications/impact-driven-event-covariates-for-time-series-foundation-models).

## Which comparisons would change the conclusion?

1. **Finish the two temperature comparisons already in progress.** For June 2024 to May 2025, preserve the stated criterion for Chronos-3. The upper endpoint of the 95% interval for WIS with issued temperature minus WIS with climatology must be below zero. Excluding the year under assessment is a consistent retrospective control. For this earlier year it includes later temperatures, which supply about 40% of the weight on average in the [reconstruction](operations_climatology.csv). The consequence for WIS is unknown. For 1 June 2025 to 8 May 2026, compare issued temperature with climatology within each model and compare models with issued temperature on identical dates. Report the two LightGBM update schedules separately. Its estimation sample includes the earlier year.
2. **Test what earlier holidays contribute.** At histories with earlier labels, move each earlier label to an ordinary day of the same weekday and season. Match the number of labelled half-hours, time of day and missingness. Keep future labels, numerical scale and meter readings fixed. Compare the correct and shifted labels over whole holiday periods. Next, repeat this test outside SENSE. This is the priority experiment for the paper.
3. **Isolate information about tomorrow.** Hold the past temperature series fixed and replace only the future trajectory with an earlier forecast for the same hours or a seasonal mean. Existing comparisons change past and future together. If the question concerns uncertainty in the weather itself, the next comparison would use multiple weather trajectories as in [Ludwig, Arora and Taylor](https://doi.org/10.1080/01605682.2022.2115411).
4. **Test an independent prior only if observations are available.** A closure schedule or planned change to clinical activity recorded before issue would supply genuinely additional information. Estimate its expected magnitude on earlier events at other trusts. Compare an additive adjustment, a numerical covariate and a text instruction with the same magnitude and time window. Score the distribution, daytime bias and peak intervals. Recompute any comparison on an earlier date with the information available on that date.

## Reproduction

The [revised LaTeX source](../advance_information_revision/main.tex) builds independently with Python, pdfLaTeX and BibTeX. The audit calculations require the restricted SENSE archive, local forecasts and model weights. From the project root, run the following for the holiday analysis. The CPU inference step is optional if the archived date means are retained.

```bash
audit=results/papers/advance_information_audit
.venv/bin/python -B "$audit/holiday.py"
/home/malzn/fm-envs/chronos3/bin/python -B "$audit/encoding.py"
.venv/bin/python -B "$audit/contrasts.py"
.venv/bin/python -B "$audit/flag_panel.py"
.venv/bin/python -B results/papers/advance_information_revision/build.py
```

[Benchmark](benchmark.md), [steering](steering.md), [temperature and warnings](operations.md) and [trust aggregates](hierarchy.md) give the remaining calculations. In the holiday files, positive values in the daily gain column denote improvements. The paired contrasts in the sensitivity file use calendar minus baseline, so negative values denote improvements. The audit scripts write their summaries beside the scripts. The figure script writes only to the revised manuscript and the audit directory.

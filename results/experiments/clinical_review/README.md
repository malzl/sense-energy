# Hospital electricity peaks in England

**[Working manuscript](profiles/revision/main.pdf)** · [Source and supplement](profiles/revision/) · [Current figure brief](profiles/figure_agent/README.md) · [Editorial sequence](profiles/README.md)

[Four-page analysis](analysis.pdf) · [Eight forecast comparisons](checks/benchmark.csv) · [Heating scenarios](electrification/acute_summary.csv)

The original notes below precede the [revised manuscript and Supplementary Information](editorial/README.md). See the [experiment record](revision/README.md) for updated comparisons. They use the existing NHS clinical forecasting panel, issued weather forecasts, hourly reanalysis and annual estates returns. The new comparisons are retrospective. The archive contains no meter readings after 8 May 2026.

**The clearest additional finding links weather to the timing of peak imports.** Among 11 acute hospitals, the share of afternoon peaks was roughly twice as high on hot afternoons as on moderate afternoons matched by hospital and calendar. Adding the issued temperature improved CRPS for peak time at all 11 hospitals in each forecast period. The average improvement on hot afternoons was larger, with wider intervals. The data cannot attribute the difference to cooling.

**The electrification analysis shows why the type of heat supply matters.** The joint scenario for heat pumps and CHP retirement raised the median peak by about 2 MW in the same six acute hospitals in each financial year. Only four hospitals had usable capacity comparisons, all with CHP. At those four, the central scenario exceeded total reported capacity even with favourable assumptions about CHP output. A lower heating requirement with CHP retained produced only two crossings in the first year and one in the second. The fraction of gas use that heat pumps could replace is the most useful quantity to measure next.

**The strongest direct forecast narrows the forecasting advantage.** The historical rank forecast from Chronos-3 Large scored 5.55% below refitted LightGBM on daily maxima. Within LightGBM, direct prediction gave the lower score. The nominal 80% interval for the original historical rank forecasts covered 69.9% of peaks. Extending the upper tail and calibrating daily maxima raised coverage to 79.6%. The reduction in overall CRPS did not recur in the earlier retrospective period. The upper tail score also gives no clear advantage to this correction.

## Results and reproduction

| Analysis | What to look for |
|---|---|
| [Observed peak timing](timing/README.md) | Annual maxima, top 1%, 5% and 10%, matched hot afternoons and cold mornings, CHP status, gaps and variation across trusts |
| [Forecasts of peak time and high imports](checks/README.md) | Issued and seasonal temperature, clock time, marginal forecasts versus dependence, threshold-weighted CRPS |
| [Heating, CHP and thermal storage](electrification/README.md) | Sample selection, annual balances, metered gas checks, limits on the timing of CHP and ideal storage |
| [Direct peak forecasts](direct/README.md) | Chronos-3 Large with 112 and 728 days, direct quantile LightGBM and refits every 28 days |
| [Published comparators](published/README.md) | Adaptations of Gilbert et al. and Amara-Ouali et al. |
| [Dependence](dependence/README.md) | Six-hour blocks, Gaussian copulas, path count and upper tail assumptions |
| [Calibration](calibration/README.md) | Retrospective evaluation of the same calibration procedure in two periods |

Run each analysis from the repository root with the archived inputs. The [combined checks](checks/README.md) describe how to rebuild the report. The verification script is [checks/verify.py](checks/verify.py). The [review archive](review.zip) contains the report, scripts, method notes and aggregate tables. It excludes case level forecasts, hospital level results and raw data. Individual tables omitted from the archive remain available in this local directory. All analyses are under the existing Git ignore rule for experimental output.

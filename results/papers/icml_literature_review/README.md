# Electricity forecasts for new hospital sites

**Updating probabilistic forecasts of levels and changes over time** · [Five-page research brief](pfn_general/calibration/brief.pdf) · [Proofs, experiments and hospital application](pfn_general/calibration/README.md)

**Correcting forecast paths while preserving changes over time** · [Research assessment](pfn_general/README.md) · [Two-page results](pfn_general/evidence.pdf) · [Methods and reproducibility](pfn_general/methods.md)

**Learning to reconcile forecasts across domains** · [One-page results](pfn/reconciliation.pdf) · [Research note and code](pfn/README.md)

**Follow-up results** · [Independent assessment of Chronos-3 trajectory forecasts](review.md) · [Weekly weather experiment](weather.md)

**Peak forecasts across meters, sites and trusts** · [Two-page results](hierarchy/peaks.pdf) · [Comparisons, interpretation and code](hierarchy/README.md)

[Six page research review](brief.pdf) · [Figure](spread.pdf) · [Aggregate results](results/) · [LaTeX source](brief.tex)

The review covers 24 studies and links to the Portuguese meter data. Pages 2 and 3 set out the closest prior work. Page 4 reports the new comparisons. Page 5 proposes a study. The existing [ICML manuscript](../icml_peak_revision/main.pdf) is unchanged.

## Research decision

The present correction selects a single capacity percentile for all weeks in a panel. A second percentile, chosen according to the forecast spread, reduces the gap in reliability between groups of clinical weeks. Whether it reduces the cost or severity of errors remains open. All comparisons here are exploratory.

The first useful test is whether information from other trusts can match the benefit of several weeks of local feedback. The [earlier study of transfer between trusts](../trust_transfer/transfer_paper.tex) varied access to meter histories. This comparison would hold meter history fixed and vary access to completed forecasts and their errors. When a site can regenerate past forecasts from the data it already has, the best local replay is an essential comparison.

Three research directions follow in order of priority.

1. **Forecast reliability at a new site.** Estimate the distribution of errors conditional on demand profile, forecast spread and local history. Evaluate a new trust, a new site in a familiar trust, and a site with ample history at the same dates. Compare a model that borrows information across sites with a rule based on two groups, a local rolling correction and a direct forecast of the required capacity. Report CRPS, the loss for the 90th percentile and operational outcomes. Select parameters on earlier dates with complete weeks only.
2. **Forecasts under different storage constraints.** A battery with more usable energy or power cannot require a higher import limit on the same demand path. Test a method that respects this ordering for every path. Hold out entire power and duration combinations, then compare the scores at these settings with direct forecasts at each setting, simple interpolation and whole-path reweighting. The current guarantee for a particular battery does not establish a guarantee for other battery sizes. Generating more settings per week gives no additional independent weeks.
3. **Demand across a trust.** Test whether the model predicts simultaneous peaks at sites with a common service, geography or trust. Separate agreement in timing from the correlation of demand levels. This is most useful for a hospital application paper when the resource under study can be shared. A sum of site imports cannot establish spare capacity at a particular electricity connection.

For the first question, [Guo et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11211479/) provide a useful model of how to measure local data requirements, and [Kock et al.](https://doi.org/10.1080/10618600.2026.2652919) provide a close statistical comparator. For the second, [Biswas et al.](https://arxiv.org/abs/2604.26668) address nonlinear reconciliation. The study would need to demonstrate a benefit beyond satisfying the constraints.

## Archived weather forecasts

The project has access to both Dynamical and Open-Meteo. This makes a local replay with historical weather forecasts a practical comparison for the transfer study. Check whether there is an advantage to pooling errors across trusts when each site can reconstruct past forecasts from its own meter history and the weather forecast available at the time.

* [Dynamical, ECMWF IFS ENS](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/) lists daily 00 UTC runs since 15 October 2020 with 51 members. Use the same run for all seven days of a demand forecast. The archive has three hour steps through hour 144 and six hour steps thereafter.
* [Open-Meteo, Single Runs API](https://open-meteo.com/en/docs/single-runs-api) lists ECMWF IFS HRES at 9 km from March 2024. Request a specific run for the deterministic comparison. This and the ensemble share ECMWF model lineage. Treat the two archives as access routes and avoid counting an overlapping run twice.

The [weekly experiment](weather.md) verified complete temperature inputs from Dynamical for all 6,014 SENSE site-weeks and checked five single runs at a public grid point on Open-Meteo. The archives give initialisation times. We assume the Sunday 00 UTC run was available by the following Monday. The experiment found no clear CRPS improvement from the temperature spread.

First compare the existing demand forecast with a correction that uses the ensemble mean temperature. Then add the spread across members while keeping the mean, sites and forecast dates fixed. Test whether a narrow demand forecast is particularly unreliable when the temperature forecasts disagree. Compare CRPS, the frequency of exceeding the limit and the size of the overrun at similar mean limits. The higher resolution forecast provides a separate sensitivity check.

## What previous SENSE experiments rule out

* In a [separate comparison of tabular models](../../experiments/tabular_transfer/summary.csv) with six weeks of meter history, Chronos-2 captured 47.44% of the attainable reduction, Causilo 41.74% and Kumo 41.46%. This was a different decision in a broader sample of 121 sites. It leaves the role of TabPFN for predicting forecast errors open.
* In the [intraday comparison](../../experiments/icml_discovery/update/scores/nhs_long.csv), the longer Chronos-3 reissue achieved CRPS 6.823, compared with 7.042 for a learned residual correction and 7.216 for the shorter reissue over 20,460 clinical site days. If intraday updating becomes the question, include the long history.
* The [current ICML study](../icml_peak_revision/README.md) already examines corrections fitted after excluding one trust. Its joint trajectory revision preserves the original schedule. The available results do not establish that preserving the schedule improves realised peak reduction.

## Calculation and scope

[Clinical sites](results/sites.csv) · [Portuguese meters](results/portugal_original.csv) · [Ontario zones](results/ontario.csv) · [Brazilian subsystems](results/brazil.csv)

The scripts need the original forecast arrays and the archived scores. The directory contains aggregate results only. The repository module [transport.py](../../experiments/icml_discovery/revision/lift/transport.py) supplies the original definitions of capacity and of the calibration map. The model input, sample selection and controller are described in the [ICML appendix](../icml_peak_revision/supplements.tex).

* `diagnostics.py` reproduces the original weekly limits, the indicators of failure and quantile loss before it compares methods. It computes the rate of exceeding either and both of the two separate limits. It uses the within-series median of the earlier difference between the original 90th percentile and the median capacity forecast. The unstratified SENSE sample contains 2,841 weeks at 76 sites. The comparison uses 2,814 weeks at 73 sites with prior spread data and both groups in evaluation.
* `split_check.py` recomputes spread and the capacity correction on disjoint halves of the paths. The 20 partitions with both directions are sensitivity checks, not independent samples. Eligibility and thresholds are recomputed for each split.
* `simple.py` estimates separate historical percentile maps for the two groups. Each series has equal weight within a group. If an earlier median is unavailable, the rule falls back to the original pooled correction. The additive benchmark uses the weighted earlier 90th percentile of observed capacity minus the original forecast 90th percentile. A constant shift matches each adjusted rule to the earlier average proposed by the pooled rule. No shift uses later outcomes. The CRPS comparison uses complete distributions.
* `support.py` evaluates the fraction of cases above every sampled value. Its overrun floor is a lower bound based on the minimum feasible capacity. In the decision tables, overrun uses replay of the actual simulated controller. The field `shortfall` is the positive part of the difference between the minimum feasible capacity and the proposed limit. These can differ after the battery runs out.
* In the CSVs, `joint` denotes the existing revision, `static` its exactly equivalent scalar capacity forecast, and `two_ranks` the proposed simple comparison. Differences are relative to the pooled correction. Quantities with suffix `wide_minus_narrow` have the opposite sign to the figure. Rates are percentages. Scores, overruns and limits are in points of the preceding mean. Empty interval cells indicate summaries for which no interval was calculated.

The intervals use 3,999 paired sets of weights across fortnights and trusts or series. They do not account for model selection, calibration estimation or the choice of which diagnostics to examine. No conclusions about actual network charges, emissions or clinical outcomes follow from this simulation.

## Reproduction

The command below runs one panel from this directory. The private arrays are required for SENSE. The inputs refer to the same directories used by the reproduction archive of the existing manuscript. No raw readings or model outputs are included here.

```bash
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH=../../experiments/icml_discovery/revision/lift
python -B diagnostics.py sites --data "$ARRAYS" --contexts "$CONTEXTS" \
    --paths "$PATHS" --work "$SCORES" --output results
```

Use the corresponding data and context folders for `portugal_original`, `ontario` and `brazil`. The Portuguese sample follows the same 64 meters over the two years. The 258 additional meters lacked calibration histories in the saved experiment and are excluded from this particular comparison. Run `python plot.py` to recreate the figure from the aggregate CSV files and `pdflatex brief.tex` twice to build the review.

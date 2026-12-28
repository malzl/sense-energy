# Compression and forecast accuracy for peak reduction

[Three-page research note](evidence.pdf) · [Full mathematical argument](exact_dimension.md) · [Results by task](summary.csv) · [Paired differences](contrasts.csv) · [Activation costs](costs.csv)

The experiments ask three distinct questions. Does a compressed ensemble reproduce the original decisions? Does the model need the discarded readings to predict the next profile? Do the features derived from compression improve a model that still sees the trajectories?

## Reading the results

[summary.csv](summary.csv) reports averages. In [contrasts.csv](contrasts.csv), delta is the first forecast minus its reference. The intervals refer to that difference. The outputs in [all_results.csv](all_results.csv) include seed-averaged results, separate comparisons with the earlier draft models, and additional controls.

- **nine** measures the percentage of scheduled power that actually lowers the simulated maximum. We give nine pairs of power and duration equal weight, then average over dates within a series and equally over series.
- **four** uses four hours and 10% of historical mean demand. **joint_0** allows the operator to choose a start for two hours at 20% or four hours at 10%, with no cost. **joint_5** subtracts a common cost of five percentage points of historical mean demand, with an option to decline. **joint** averages the net benefit uniformly over costs from zero to 20 points. These three net results use historical mean demand as their denominator. The costs illustrate the decision and are not estimates of clinical or financial costs.
- **mse** is the mean squared error for the normalised action value, averaged equally over durations, capacities and starts within each duration. It is an auxiliary diagnostic. It does not evaluate the full trajectory distribution.
- **history** uses 28 reference trajectories. On SENSE the marginal forecasts use Chronos-3 Large and the temporal dependence uses ranks of earlier forecast errors. The public studies use earlier profiles. **nested**, **separate**, **direct** and **alternative** are the previously selected models and historical mixture. **selected** under the weekday experiment mixes the reference with the empirical distribution of earlier outcomes for the series and exact weekday. The weekday distribution stays fixed on test dates.
- **compact** means that the fitted network receives only the calendar and quantities recoverable from the individual compressed trajectories. **augmented** adds the original readings. **raw** retains the calendar and original readings but removes the compressed features. **value** predicts fractional capacity used with binary cross entropy. **separate** predicts a distribution over spans in each power band. **endpoint** restricts the score of a span to a sum of start, end and duration scores. It uses compressed inputs. The restriction need not hold in real data.
- The model names above normally include a validation-selected mixture with the same original ensemble. A fitted weight of zero reproduces the reference. The reference values can be computed without the discarded readings. The suffix **alone** removes the mixture at the same checkpoint. In each task folder the selected.csv and endpoint_selected.csv files identify weights and epochs.
- **zero_4** retains the four highest values and their positions and fills the remaining positions with zeros. **floor_4** fills them with the fifth largest value, equivalently retaining four differences above that value. Both use four readings and four positions in the latter representation. The same definition applies to other values of k. With k equal to the maximum duration H, the second method is exact since no eligible window contains all H+1 highest indices.
- **coordinates** uses the new H-dimensional continuous representation. It reconstructs the same benefit for each action. The transformed model inputs use the decoded vector h in the proof. Neither the real coordinate count nor the reduction in the number of predictive scores directly measures inference time, memory usage during fitting or the cost of the original forecast.

## Comparisons and limits

The primary input comparison (remove_raw_span_target) omits original readings and leaves the compressed information. The ablation (add_compressed_to_raw) tests the other direction. It removes the compressed features and keeps the original readings. We ran that diagnostic after inspecting the first comparisons. The settings for this ablation came from the fit with both inputs, which can favour the model with both. No test cases were excluded and no test outcomes determined the epoch or mixture parameters in these comparisons. This is a retrospective, exploratory analysis of previously studied data. The intervals do not account for model selection, repeated examination of the same observations or multiple comparisons.

The inputs use six daily harmonics (sine and cosine for each of three frequencies) and seven weekday indicators. The compressed inputs include h for each member, the mean and standard deviation of h and of its support indicator at each period, and three summaries at the scheduled powers. The additional inputs are the 28 original readings and their mean and standard deviation. Unused inputs are zeroed to match the architecture and initialisation. All comparisons retain the original normalisation by a known historical mean. In particular, they do not train a new foundation model or forecast directly from past meter readings alone.

For each panel, we selected the epoch and fitted weight using the final fifth of the original training dates. We kept the original forecast horizons, data restrictions and gap before validation. We refitted on eligible training cases with the same seeds as the main study. We scored each seed separately before averaging the realised outcomes. The paired intervals use the original 3,999 draws of cluster weights and common 14-day block weights. ENTSO-E and each Solar task have only 20 common forecast dates. The Solar tasks describe the same series at two resolutions. Redset tasks overlap. Only the electricity panels have a direct interpretation as reductions in power.

The costs exercise asks how much a simple approximation can change a decision when the operator can decline to act. It does not establish a practical advantage over retaining the full ensemble. Existing studies also evaluate forecast scenarios through a battery scheduling problem, for example [Optimizing electricity peak shaving through stochastic programming and probabilistic time series forecasting](https://www.sciencedirect.com/science/article/abs/pii/S2352710224007319). The contribution here is specific to choosing a single window before observing the profile. A battery controller that adjusts output during the day requires further information.

## Reproduction

These are additional scripts for the existing ICML project. Use the same environment, saved training and test arrays, the original temporal selection checkpoints, and the original review_rerun tables. See the [earlier study](../review_rerun/README.md) for preparation. The original data and trained weights are not part of this directory. Clinical replication requires authorised access. A full rerun from this directory can use the following commands. Reduce the concurrency to match the available CPUs. The script arguments specify parallel fits.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B coordinates.py
python -B weekday/run.py
for task in nhs electricity redset fev_entsoe_15T fev_redset_15T fev_redset_1H fev_solar_with_weather_15T fev_solar_with_weather_1H; do
  python -B coordinates.py "$task"
  python -B learn/compare.py "$task" 6
  python -B learn/endpoint.py "$task" 3
  python -B learn/ablate.py "$task" 6
done
python -B costs.py
python -B summarise.py
python -B render.py "$(mktemp -d)"
```

The [timing code](runtime/runtime.py) gives instructions for the native CPU experiment. Compare the two fused runs, which use the faster direct baseline. The timings are descriptive and depend on compiler, hardware and host load. The public five-minute panel also requires the fev data cache.

A session ended during several refits. They resumed from the saved training-period validation choices. The separate ablation refits check the full-input span predictions against the same settings. The aggregation script checks these values and the original methods against the archived scores.

# Choosing model time steps for traffic forecasts

The experiment asks how well an earlier forecast record can identify a suitable model time step for a frozen forecaster. Every comparison within a source and recording interval uses the same series, issue times, histories and target values. Original is the only forecast that receives the measurements within each recorded mean.

## Data

We use the hourly files in the [public fev archive](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc). The forecasts use the final complete calendar year of each file. The [Madrid traffic panel](https://github.com/LibCity/Bigscity-LibCity-Docs/blob/master/source/user_guide/data/raw_data.md#m_dense) has 30 series in 2019. The [Seattle freeway speed panel](https://github.com/zhiyongc/Seattle-Loop-Data) has 323 in 2015. The hourly archive contains 8,760 finite values per series in each year. These comparisons use new forecast origins and do not reproduce the official benchmark tasks.

We form consecutive means of 3, 5 or 7 hours from 1 January at midnight in the archive. The five- and seven-hour intervals do not divide a day. Blocks can span midnight, and a particular clock hour need not be a block boundary each day. We use the timestamps as recorded. All issue times fall on the same calendar grid for the three intervals, whose least common multiple is 105 hours. At issue index k, the forecast starts 105 × (12 + k) hours after the start of the year. The 72 indices run from 0 to 71. Each history covers precisely 315 hours. The last observation in a history ends at the issue time and the first target starts then. Every outcome is available before the next forecast. The grid visits eight distinct times of the week and repeats after 35 days.

The first 24 origins run from 22 February 12:00 to 3 June 03:00. They initialise the choice of factor. The remaining 48 run from 7 June 12:00 to 30 December 03:00. Every earlier outcome can inform a later choice. There are 1,440 Madrid and 15,504 Seattle evaluation cases on each grid. The primary horizon uses the smallest number of whole blocks that cover at least twelve hours. The analysis with four blocks throughout checks sensitivity to this choice.

| Recorded interval | Observed means | Primary target blocks | Primary duration | Four blocks | Factor for 24 positions per day | Factor for 48 positions per day |
|---|---:|---:|---:|---:|---:|---:|
| 3 h | 105 | 4 | 12 h | 12 h | 3 | 6 |
| 5 h | 63 | 3 | 15 h | 20 h | 5 | 10 |
| 7 h | 45 | 2 | 14 h | 28 h | 7 | 14 |

Allowing only complete blocks prevents exact matching of the duration across the three intervals with this checkpoint. The shortest common duration is 105 hours. A model with 24 positions per day would require 105 outputs to cover it. The model supplies 64 in one pass. For the primary analysis there are 12,960 Madrid and 139,536 Seattle target means across the three grids. Their periods overlap across grids. Each target represents a recorded mean rather than an independent replicate.

## Forecasts and scale selection

We use the released [Chronos-Bolt Tiny checkpoint](https://huggingface.co/amazon/chronos-bolt-tiny/tree/b2a474ce261ca45f27a2113e01fc731cf34f9095) without additional training. At each origin we apply the model separately to each series in float32. Direct uses one position per recorded mean. The other ten factors repeat each recorded mean 2, 3, 4, 5, 6, 7, 8, 10, 12 or 14 times. Each input fits the 2,048 positions of the checkpoint. No factor requires a second generation step or truncation. For a block of r hours, factor f represents 24f/r positions per day. Original uses all 315 observed hourly inputs and aggregates its predictions at the hourly interval.

For each subinterval we sort the nine predicted deciles and give each extreme decile probability 0.15 and each interior decile probability 0.10. We average equal ranks within each target block. The CRPS is exact for this discrete distribution. MAE uses the mean of the ordered median predictions. Scores equal 100 times the raw score divided by the mean of the first 1,260 hours of that series. This scale precedes the first forecast and can be recovered exactly from any of the three grids. We give equal weight to all blocks, dates and series within each comparison.

The following choices minimise earlier mean CRPS. Ties resolve in favour of the smaller factor.

- **rolling** uses a single factor for a source and recording interval. At every origin t from 24 to 71 it averages over all series and all origins strictly earlier than t.
- **frozen** retains the factor selected at origin 24 for all 48 subsequent comparisons.
- **per_series** updates the choice separately for each series from its earlier forecasts.
- **two_scales** updates the pooled choice from only the two factors that correspond to 24 and 48 positions per day. **slots24** and **slots48** always choose their respective fixed factor.
- **best_fixed_afterwards** in the choices file describes the best single factor in hindsight across the 48 later origins. No policy receives this value.

The initial source choice followed exploratory tests that included parts of these two calendar years. The results are retrospective. At the level of individual forecasts, every choice uses only earlier scores. The procedure does not establish that either source was absent from pretraining.

## Statistical forecasts

All statistical references use the recorded block means. When a historical block at the required clock time falls between two recorded means, we interpolate linearly between their centre times. This interpolation uses only the completed history.

- **seasonal** gives equal mass to twelve historical values for the same clock time on the preceding days. The latest candidate is one day earlier, except for the fourth seven-hour block in the sensitivity analysis where the latest available candidate is two days earlier.
- **lag_day** and **lag_week** are point masses on the latest daily and weekly values at that time. **cal_day** and **cal_week** add the empirical distribution of all earlier forecast residuals for that series and lead.
- **ridge** fits one pooled linear regression per lead on earlier origins. The eight predictors are the latest three eligible daily observations at the same clock time, the weekly observation, the mean and standard deviation of the twelve daily observations, and the final two completed block means. Inputs and targets are divided by the historical series scale. The predictors are standardised on the fit sample. The penalty is 0.05 times the sum of squared slopes added to mean squared error. The intercept is unpenalised. From origin 8 onwards, each fit uses only earlier origins. The predictive distribution adds the empirical residuals of the same series and lead from those earlier fits. Neither the model predictions nor these residual forecasts are clipped.
- **control_choice** selects the best of these six procedures across series by mean CRPS from origin 12 through the preceding origin. This gives every procedure a common comparison period after the initial residuals become available.

These fitted references have access to past outcomes across earlier forecast origins. They test the value of the model relative to local statistical forecasting. The comparison between Direct and its repeated versions isolates a different question about applying an unchanged model to the identical observed history.

## Comparisons

Gain is 100 × (1 − alternative CRPS / reference CRPS). Positive values favour the alternative. The central 95% intervals use 3,999 paired draws of independent exponential weights on six successive blocks of eight origins. The same weight applies to all series and methods at an origin. Columns lo4 and hi4 use twelve blocks of four origins. The intervals condition on the data sources, fixed model, evaluation design and sequence of choices. They measure sensitivity to the observed calendar periods. They do not estimate uncertainty from selecting the tasks themselves.

For each recorded mean y, write W for the predicted mean under common ranks and W' for an independent copy. Let a = E|W − y|, b = |E W − y| and d = E|W − W'|/2. For the fixed discrete marginal forecasts, the score under any dependence within the block lies between max(0, b − d) and (a + b)/2. Direct and the statistical forecasts give the law of the mean itself. Their bounds equal the score. For the paired difference, subtract the upper bound of the alternative from the lower bound of the reference for a lower bound, and conversely for an upper bound. The difference is zero if choices use exactly the same forecast with the same coupling. Positive diff_lower establishes the ordering for all such couplings conditional on the choices made under common ranks. Overlap leaves the ordering unresolved.

## Reproduction

The scripts require the hourly archives and the checkpoint above. The default archive location is the Hugging Face cache and the default local checkpoint path is /tmp/sense-icml27-bolt. Set ROLLGRID_DATA to the snapshot directory and ROLLGRID_BOLT to the directory containing config.json and model.safetensors to use other locations. The code checks SHA-256 digests before inference. The run used Python 3.13, NumPy 2.5.3, pandas 2.3.3, PyArrow 25.0.1, PyTorch 2.5.1, chronos-forecasting 2.3.1 and transformers 5.16.1.

From the project root on Linux, run the following commands. The first uses three processes with two CPU cores per process by default. Use --workers 1 to run sequentially on two cores. Existing complete arrays are reused. The scoring and validation commands run independently of the checkpoint once these arrays exist.

```bash
P=code/scripts/icml_comparison/rollgrid
.venv/bin/python -B "$P/run_grid.py"
.venv/bin/python -B "$P/evaluate.py"
.venv/bin/python -B "$P/validate.py"
.venv/bin/python -B "$P/report.py"
```

The [result directory](../../../../results/experiments/icml_comparison/rollgrid/) contains one array for each source, recorded interval and factor. Factor zero denotes Original. The four axes give origin, series, target block and unscaled metric (CRPS, lower bound, upper bound and MAE). The CSV files contain only aggregate scores and choices. The scores files summarise each policy, pairs compare policies, factors give the error at each fixed factor, and choices record the decision and evaluation scores at each forward origin. The matched and four variants share their three-hour results.

The independent checks compare discrete CRPS with explicit enumeration, sample joint distributions with the same marginals, recover the correct target boundaries on a linear ramp and change future labels to test the chronology. They reconstruct all 48 pooled choices from the original arrays and compare the reported changes with the paired scores.

The overview file gives the main comparative scores with one row per source, grid and reference forecast. The additional rows marked equal first average the three scaled CRPS values at each origin with equal weight per grid. Only then do we calculate the percentage reduction. The same draw of calendar weights applies to all three grids. These summaries keep the two cities separate.

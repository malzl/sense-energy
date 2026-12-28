# Do forecast corrections need decoder states?

The frozen forecasts are identical across comparisons. For each training example we fit ridge regression to the error at the nominal median and add the same correction to each predicted quantile. The experiment evaluates a location adjustment. The regression does not estimate a new distribution of residuals or the probability of earlier training exposure.

On the clinical sites, a correction with only weekday and issue time indicators lowered later CRPS more than a correction with the frozen decoder states alone. Combining both improved CRPS further. In Portugal the same correction raised CRPS on the initial set of training dates. The interaction between data coverage and correction matters for any claim beyond these samples.

## Chronological comparison

We used the same 2,048 later cases per panel, the first four training permutations, an equal share of the four issue times and a ridge penalty of one throughout this table. The dependent variable is the residual from the frozen Chronos-Bolt Tiny forecast, divided by the standard deviation of the initial week of observations. We predict one residual per half hour of the target day. Each row gives the mean scaled CRPS over half hours, cases, issue times and assignments.

| Regressors for the correction | SENSE | Portugal |
| --- | ---: | ---: |
| No correction | 12.608 | 8.172 |
| Decoder state | 11.481 | 8.626 |
| Calendar | 10.846 | 8.296 |
| Historical measurements | 11.535 | 8.190 |
| Historical measurements and calendar | 10.973 | 8.156 |
| Decoder state and calendar | 10.525 | 8.721 |

The calendar model adds indicators for weekday and issue time. With separate coefficients for every half hour, this estimates a daily residual profile. The historical measurements comprise the 336 half hours available at 16:30 plus the observations that have arrived by the forecast issue time. We normalise each reading by the mean and standard deviation of the first 336 readings and insert zeros for unavailable subsequent readings. Each feature group has unit Euclidean norm unless it is identically zero. When we combine two groups we normalise the combined vector again. The calendar and historical corrections use no decoder states, although all corrections depend on the released forecasts. The [standalone ridge model](README.md) provides the separate comparison without neural forecasts.

The gain over the calendar correction from adding decoder states is 2.96% in SENSE. The gain over frozen forecasts for this combination is 16.53%. These two comparisons address different questions. The combined correction worsens CRPS in Portugal by 6.72% relative to the frozen forecast in this sample.

## Number of observations per coefficient

A regression for each forecast lead uses 63 sets of coefficients. The 48 target half hours correspond to zero-based leads 15–62, 14–61, 8–55 and 0–47 at the four issue times. Only leads 15–47 have the full training sample. This matters because the target-indexed model estimates each of 48 sets of coefficients from all observations.

Every target half hour from index 15 through 32 uses only fully supported leads at all issue times. This gives the same number of observations per coefficient under both approaches. The percentages below give the change in later CRPS when we switch from lead to target indexing. Positive entries indicate a reduction. The score for the corresponding frozen forecast without any correction is also available for each period in [the complete results](comparator_summary.csv).

| Regressors | SENSE, full day | SENSE, 07:30–16:30 | Portugal, full day | Portugal, 07:30–16:30 |
| --- | ---: | ---: | ---: | ---: |
| Decoder state | 4.69% | 1.67% | 0.15% | −1.51% |
| Calendar | 7.66% | 3.11% | −0.17% | −0.63% |
| Historical measurements | 7.80% | 1.90% | 2.86% | 1.09% |
| Historical measurements and calendar | 8.93% | 3.41% | 2.40% | 0.63% |
| Decoder state and calendar | 8.71% | 4.38% | −0.05% | −1.59% |

Restricting the comparison also changes the hours at which we score. The smaller gains in this period cannot be ascribed uniquely to the number of examples available per lead. For the clinical sites the unadjusted score is 21.268 over those 18 half hours and 7.413 across the other 30. A fixed hour of day can predict a systematic error even with the decoder held fixed.

## Data coverage

The training sample in SENSE comprises 72 sites on 228 dates. The later subsample covers 76 sites across 324 dates, of which 21 site-days are at sites absent from training. In Portugal the 1,920 training examples span 80 customers but only 24 dates on four weekdays. The 2,048 later observations include all 80 customers and 346 dates. The three weekdays absent from training account for 42.7% of later cases. The training sample provides no evidence on the weekday coefficients for those days.

To assess the importance of weekday coverage, we reassigned training dates for Portugal while retaining 24 observations per customer, 1,920 examples overall, four balanced assignment draws and exactly the same 2,048 evaluation cases. For each customer we drew six groups of four valid dates a fortnight apart. We sampled uniformly from all eligible sequences with at least nine days between successive groups. For the first alternative we restricted dates to the four original weekdays. The second allowed all seven weekdays.

| Training dates | Distinct dates | Calendar | Decoder state | Both | History and calendar |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original four weekdays | 24 | 8.296 | 8.626 | 8.721 | 8.156 |
| Four weekdays, dates vary by customer | 167 | 8.301 | 8.591 | 8.629 | 8.210 |
| All weekdays, dates vary by customer | 286 | 8.254 | 8.340 | 8.330 | 8.029 |

The frozen forecast scores 8.172 in every row. The additional error from the decoder correction falls from 5.55% to 2.06% with the wider sample. On the 874 evaluation cases whose weekdays were initially absent, the excess error falls from 9.31% to 5.88%. The direction differs from SENSE in every schedule. Calendar selection alone cannot explain the difference. Each schedule uses a single set of training dates. The new schedules also change seasonal coverage and correlations across customers.

## Interpretation and checks

We verified all 384 later score entries for the original decoder regression across the two calibration methods, four issue times, two schedules, three penalty values, four assignment seeds and two panels. The maximum absolute difference was below 0.0000002. The check used the same frozen forecasts, a separate regression routine and a second formula for CRPS based on the spacings of the sorted deciles. Assigning the larger endpoint weights after sorting changes the uncorrected later scores by less than 0.00001 on both panels.

The comparison is exploratory. The four seeds vary the issue times assigned during training and share the same later observations. No interval for variation across years or institutions is implied. The combined correction remains worth comparing against a calendar correction on further panels. These results do not support a claim that the decoder representation is generally superior for postprocessing.

The archived SENSE and Portugal arrays and the local Chronos-Bolt Tiny checkpoint are required for reproduction. [Individual experiment summaries](comparators.csv) give only scores averaged across cases. [The training calendar check](shift_summary.csv) reports separate results for weekdays present in the original sample and for the remaining weekdays.

~~~sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=code/scripts/icml_comparison/followup/theory
for f in comparators day_shift compare_check; do
  nice -n 15 .venv/bin/python -B "$D/$f.py"
done
~~~

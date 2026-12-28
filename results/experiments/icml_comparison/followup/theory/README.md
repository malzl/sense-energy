# How far does an advantage from training at one issue time extend?

## Findings

A model can benefit from seeing a date during training even if that benefit barely depends on the issue time used in training. In a controlled ridge regression experiment, changing the position of each measurement in the input vector changed how much the advantage extended to other issue times. This comparison concerns which forecast appears preferable. The improvement in subsequent forecast accuracy was considerably smaller.

We assigned each target day to one of four issue times. For each of the four forecasts, we subtracted the scaled CRPS with that day in the training data from the score after removing that day. Positive values measure how much the forecast benefits from reuse. The table shows the mean reduction on dates assigned to 16:30, across 24 random assignments. Each row uses the same inputs and target observations as the other rows in that panel.

| Panel | Index for inputs and outputs | 16:30 | 17:00 | 20:00 | Midnight |
| --- | --- | ---: | ---: | ---: | ---: |
| SENSE | Issue time, time of day | 1.036 | 0.372 | 0.061 | 0.057 |
| SENSE | Issue time, forecast lead | 1.027 | 0.334 | 0.035 | 0.015 |
| SENSE | Target time, time of day | 0.926 | 0.880 | 0.840 | 0.794 |
| Portugal | Issue time, time of day | 0.974 | 0.294 | 0.043 | 0.028 |
| Portugal | Issue time, forecast lead | 0.790 | 0.231 | 0.034 | 0.012 |
| Portugal | Target time, time of day | 0.668 | 0.631 | 0.590 | 0.560 |

With output times fixed, the first and third rows for each panel isolate the effect of input alignment. When inputs count back from the issue time, a measurement moves one column when the issue time moves half an hour. When inputs count back from the start of the target day, the same measurement remains in the same column at each issue time. At midnight, reuse then retains 86% of the original 16:30 benefit in SENSE and 84% in Portugal. With inputs indexed from issue time, the corresponding percentages are 5% and 3%. The difference persisted at ridge penalties 0.1 and 10 (primary value 1). The extra comparison by forecast lead checks whether the effect persists when the output index moves with the issue time.

To summarise all four assignments, we compared the mean advantage on the diagonal with the mean across the twelve remaining cells. Positive differences indicate that reuse confers a larger benefit at the assigned issue time. The ranges describe variation over assignments to the same dates. They do not capture uncertainty across sites or future years.

| Panel | Input and output indexing | At assigned time | At other times | Difference | Range over 24 assignments |
| --- | --- | ---: | ---: | ---: | ---: |
| SENSE | Issue, time of day | 1.058 | 0.109 | 0.948 | 0.933–0.960 |
| SENSE | Issue, lead | 1.009 | 0.077 | 0.932 | 0.919–0.942 |
| SENSE | Target, time of day | 0.910 | 0.818 | 0.092 | 0.080–0.104 |
| Portugal | Issue, time of day | 1.054 | 0.083 | 0.972 | 0.946–1.011 |
| Portugal | Issue, lead | 0.793 | 0.061 | 0.732 | 0.711–0.754 |
| Portugal | Target, time of day | 0.674 | 0.592 | 0.081 | 0.072–0.105 |

**Which forecast would a user choose?** When trained equally at each time, both the model indexed by lead and the model aligned to the target favoured midnight in both datasets on average. When approximately 70% of training forecasts used 16:30, the model indexed by lead favoured 16:30 in both panels, including on later dates. Training composition can change actual future performance. In these experiments the best issue time by mean score was always the same on reused dates and after leaving each date out. This pilot therefore does not reproduce the reversal for Chronos-Bolt.

We also predicted the ranking after retraining at unequal shares from the balanced matrix alone. For the model indexed by lead this predicted the correct winner on reused dates in 24 of 24 assignments in each panel. For target alignment this held for 15 of 24 assignments in SENSE and 5 of 24 in Portugal. The balanced matrix gives an exact ranking under different evaluation weights. Its use to predict rankings after refitting has limits, especially for similar scores.

**Accuracy on later dates.** For equal training shares we averaged CRPS over the four times, all later dates, and the first four training assignments. Under issue and lead indexing the scores were 11.994 in SENSE and 9.169 in Portugal. Target alignment gave 11.735 and 9.152, reductions of 2.16% and 0.18%. The differences in the effect of reuse are much larger than the gains in accuracy. These are exploratory results for linear models, with no evidence to date that a foundation model responds similarly.

## Experimental design

We used the chronological electricity samples in the existing study. We grouped pairs of dates by series and weekday, combined adjacent pairs and removed any final unmatched pair. The resulting 403 groups of four dates in SENSE (1,612 days across 72 sites) and 480 groups in Portugal (1,920 days across 80 customers) have at least nine days between target dates within each series. Later evaluation covers the original 19,950 site days across 77 sites and 27,760 customer days across 80 customers. Five clinical sites appear only in the later sample of this pilot. All forecasts predict the 48 half hours of the same target day.

We drew an independent permutation of the four issue times for each group. To change the training proportions we selected the nearest integer to 60% of the groups at random and assigned all four days to 16:30, while other groups retained their balanced assignments. We used the actual fractions in the calculation. The samples, assignments, number of training dates and issue times were the same across model variants. We reallocated dates 24 times. Training comprises 288 fits across two datasets, two schedules, three variants and 24 assignments, before sensitivity checks. We did not tune the penalty.

The mean forecast uses a common ridge regression with one output per half hour. Each input has the latest 336 readings, one indicator per weekday and one per issue time. We normalise the observations and targets by the mean and standard deviation of the initial 336 readings available by 16:30. We floor the standard deviation at $10^{-4}$. The 336 normalised inputs are divided by $\sqrt{336}$, with zeros elsewhere in the 351 positions for target alignment. We minimise the sum of squared residuals plus the squared coefficient norm, including indicators. For the model indexed by lead only the leads corresponding to the target day contribute to the objective for an example. This changes which observations train a shared output coefficient.

For each half hour we use a Gaussian forecast with standard deviation equal to the root mean squared difference between readings a day apart in the initial history, divided by $\sqrt 2$, with a floor of 0.05 in normalised units. This common scale depends only on the past, so the change in [Gaussian CRPS](https://scoringrules.readthedocs.io/en/latest/generated/scoringrules.crps_normal.html) isolates the mean forecast. These forecasts have no empirical calibration guarantee. We multiply the average CRPS in original units by 100 and divide by the fixed historical series mean used in the paper. We hold that evaluation divisor constant after removing a date. We withhold one series and date at a time for the analytical calculation. This leaves other series on that date in training. The separate later period addresses forecasts on entirely later dates.

## Why the representation matters

For one output let $x_a$ be the column vector of inputs at the assigned time, $x_b$ the inputs for the alternative forecast, $X$ the design matrix and $Q=(X^\top X+\lambda I)^{-1}$. Let $r_a=\hat y_a-y$ and $h_{ba}=x_b^\top Qx_a$. The formula for deleting one observation follows by substituting the original and updated coefficients into their normal equations.

$$
\hat y_b^{(-i)}-\hat y_b=\frac{h_{ba}}{1-h_{aa}}\,r_a.
$$

The direct outputs share a target value. The coefficient $h_{ba}$ measures how much the influence of a training observation extends to another input. In SENSE the mean $h_{ba}$ falls from 0.0806 at the assigned 16:30 to 0.0032 at midnight for inputs indexed from the issue time. With inputs aligned to the target it falls from 0.0786 to 0.0707. In Portugal the corresponding changes are 0.0616 to 0.0009 and 0.0611 to 0.0537. The change in CRPS also depends on the two residuals and the uncertainty scale. For lead indexing the formula applies to each available lead with the actual training label for that lead, which can differ from the target half hour under evaluation. An observation outside a lead has zero influence on that output.

We verified the analytical deletions against explicit refits at selected dates and output indices in each dataset and training schedule. The primary balanced estimates and independent sensitivity calculations agree to numerical precision.

## Reproduction

Run the following commands at the repository root with the cached inputs already in place. The restricted SENSE data must remain in the authorised workspace. Only aggregate outputs are saved.

~~~sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=code/scripts/icml_comparison/followup/theory
for f in pilot rolling sensitivity report bounds verify; do
  nice -n 15 .venv/bin/python -B "$D/$f.py"
done
~~~

[Theory and limitations](STABILITY.md) gives the calculation for more than two tasks and the assignment intervals. [Cell means](means.csv), [training proportions and winners](rankings.csv), [penalty sensitivity](sensitivity.csv) and [mean differences](diagonal.csv) reproduce the comparisons. The data columns use issue for the first model, rolling for the lead model and target for the last.

[Corrections to frozen Chronos-Bolt forecasts](COMPARATORS.md) compares the decoder states with weekday indicators and historical observations. It also examines incomplete coverage of weekdays in the Portuguese training sample.

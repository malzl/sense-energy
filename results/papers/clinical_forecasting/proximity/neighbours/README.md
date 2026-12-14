# Four nearby sites as predictors of imports on the following day

We tested the four predictors from `code/scripts/hospital_forecast/spatial.py` on the current panel. We used the training sample, forecast inputs and tree settings of the [comparison of spatial predictors in LightGBM](../trees/README.md). We estimated the median with LightGBM and derived forecast distributions from validation residuals. This exploratory test assesses the contribution of the most recent meter history at nearby sites, after we account for the corresponding history at the target, historical imports, the calendar and issued temperature forecasts. Every model uses the same pooled training data.

## Forecast inputs

We selected the four nearest other sites by great circle distance between postcode centroids. As in the earlier study, two sites may have the same centroid. We selected the comparison sites before we assessed availability. At 16:30 local time, we retained neighbours with at least 269 original readings over the last 336 half-hours and at least one original reading in the last 48 half-hours. Each eligible neighbour received equal weight. For the control, we applied one common random permutation to the rows and columns of this network (seed 413). Neither the geographical network nor the permuted network permits a site to contribute to its own neighbour estimates.

Before exclusions for missing readings, the median distance over the [308 directed pairs](networks.csv) was 10.2 km, compared with 170.5 km after permutation. The two sites belonged to the same trust in 184 pairs and 28 permuted pairs. Thus a comparison with the permutation reflects differences in both distance and trust membership.

Each site supplied its latest reading, its mean import over the latest six hours, and the changes in mean imports over the latest 24 and six hours relative to the same periods one week earlier. We divided all four by the mean import over the preceding week up to issue, with a lower limit of 0.1 kWh per half-hour. We used the same procedure as the main study to fill missing readings with data available by the issue time. All models have the 37 local predictors of the LightGBM model with issued temperatures plus these four local summaries. Two summaries correspond to the most recent load and mean over six hours already present in the original predictors. We retained them in every model to reproduce the earlier specification. Separate models add the mean of each summary among geographical or permuted neighbours.

## Estimation and scoring

Each fit used the same 203,745 training rows from 50,949 site-days, with one observed half-hour drawn per six-hour period (1 June 2023 to 30 March 2025). We used all 203,933 eligible validation readings from 1 April to 30 May 2025. All three models used the same 1,199,016 original observations at 77 sites on 340 dates from 1 June 2025 to 8 May 2026 for testing.

We fitted each conditional median with LightGBM on the training sample. We allowed up to 200 trees with 31 leaves, a learning rate of 0.075, 127 histogram bins, seed 413 and a stopping patience of 25 trees. We used the validation sample to select the number of trees and to estimate the residual distributions.

For each model, we divided the observed import by the mean import over the seven days up to issue and subtracted the predicted median in the same units. We pooled these validation residuals across sites separately for each of the 48 half-hours. At each half-hour in the test period, we added the empirical 5th, 10th, 25th, 50th, 75th, 90th and 95th percentiles of the corresponding residuals to the predicted median. We multiplied these quantiles by the mean import over the seven days up to issue, interpolated to 13 probabilities and set negative predictions to zero. This procedure assumes a common residual distribution on the relative scale at a given half-hour within each model. We applied the same procedure to all three models. The estimates and residual distributions remained fixed throughout the test period.

The study CRPS scorer integrates the quantile function with constant tails. Scores are percentages of mean half-hourly imports during estimation, with sites weighted equally.

The [scores](scores.csv) include tree counts. The [paired comparisons](contrasts.csv) use model minus reference in percentage points, so negative changes favour the added predictors. Each interval uses 3,999 paired resamples of common 14-day blocks across all sites. The intervals condition on the estimates, the training sample and the one permutation.

## Forecast accuracy

The mean scaled CRPS was 10.76112% for local predictors, 10.76116% with nearby sites and 10.76155% with permuted sites. Table 1 shows that the changes were small relative to uncertainty across the 25 calendar blocks.

| Comparison | Change in CRPS (percentage points) | 95% interval | Sites with lower CRPS out of 77 |
|---|---:|---:|---:|
| Nearby sites versus local predictors | +0.00003 | [−0.01332, 0.01268] | 37 |
| Permuted sites versus local predictors | +0.00043 | [−0.00779, 0.00977] | 31 |
| Nearby sites versus permuted sites | −0.00040 | [−0.01858, 0.01579] | 40 |

These four summaries gave no clear gain for forecasts one day ahead. All three models reached 200 trees. The comparison concerns this specification with common residual distributions across sites. The models in the main study estimate each quantile separately.

## Reproduction

Run from the repository root with the governed input files, the archived v2 panel and the local Python environment.

~~~bash
p=results/papers/clinical_forecasting/proximity/neighbours
.venv/bin/python -B "$p/compare.py"
.venv/bin/python -B "$p/verify.py"
~~~

The second script computes the distances between sites in each pair and counts pairs of sites within the same trust. It changes all later readings and the latest observation at the target site in separate tests for one issue in each period. It verifies that the neighbour summaries remain unchanged and checks the paired contrasts against the scores.

# Do forecast paths add information about peaks and large changes?

Research assessment, 18 December 2026

**I would stop the proposed ICML paper at this point.** A second query of Chronos-3 Base accounted for nearly all the improvement in forecasts of the largest change. The remaining case for paths is a decision that requires the order of the observations. The simulated battery experiment gave only a small improvement over a model that generates paths directly.

## What accounts for the improvement?

Suppose a forecaster wants to know the largest change between two consecutive observations tomorrow. We can forecast each observation, construct possible paths and take the largest change along each path. We can also transform the **observed history** into absolute changes and ask Chronos-3 Base for the distribution of their future maximum. We call this largest absolute change the ramp. The second approach needs no reconstruction. To compare the two approaches, we excluded the change across the start of the target period in every calculation.

Table 1 shows what we gained when we added the second query to the forecasts of sums and extrema. Each entry is the percentage reduction in continuous ranked probability score (CRPS) for the largest absolute change. Each column uses the same proposed paths and a different reference. A positive entry favours reconstruction with the additional query.

| Table 1. Sample | Against reconstruction without the extra query | Against PathFM-300M | Against the extra query alone |
|---|---:|---:|---:|
| Original 31 public tasks | 6.37 | 4.04 | 0.33 |
| Four tasks within the original sample with intervals below one hour | 10.09 | 19.89 | 0.25 |
| Seven additional tasks with intervals below one hour | 29.05 | 6.81 | 0.40 |
| SENSE, 18,535 site days | 5.55 | 3.74 | 0.62 |

On SENSE the additional query reduced ramp CRPS from 11.191 to 10.569, with lower scores at 67 of 77 sites. The direct query scored 10.635. The advantage over this direct forecast was 0.62% [−0.25, 1.55]. The corresponding estimates were 0.33% [−0.40, 1.16] across the 31 public tasks and 0.40% [−0.42, 1.38] across the seven additional tasks. The distinction matters because a forecast of the largest change requires much less computation than the reconstruction of 32 complete paths.

The four public tasks in the second row motivated a separate check on the remaining tasks with a minute interval in their name. We used the same target histories for every method, with no additional covariates. The seven tasks cover six data sources and 2,439 eligible target windows. One KDD window had an incomplete outcome. The direct query alone improved on PathFM by 6.43%. The advantage of the reconstructed paths over PathFM ranged from a 10.8% deterioration on ENTSO-E at 30 minutes to a 19.0% improvement on ETT at 15 minutes. Sampling frequency alone does not explain the variation.

The mean gain against reconstruction without the extra query also depends on the tasks. The median gain was 0.20% in the original 31. Excluding hourly ERCOT reduced the geometric mean gain from 6.37% to 1.02%. These comparisons assess a hypothesis that emerged during the analysis. The four original tasks overlap the first row and must not be counted twice.

## How well do the paths forecast other outcomes?

Table 2 compares forecasts on the same 7,075 selected windows across 31 public tasks from 17 data sources. We used the [released PathFM scorer](https://github.com/autogluon/PathFM/tree/8a3a42c05ce84981bc0fa292d5503b3f2ea22a8b) with 32 paths and no exclusions among the selected windows. The combined loss is the geometric mean of paired loss ratios across tasks and six scores. These comprise the energy score, the variogram score, the energy score of changes and CRPS for the sum, maximum and first passage. The first three scores assess more general properties of the paths. The ramp score in Table 1 is separate. The figures below describe the selected cases and cannot be compared directly with published leaderboard skill.

| Table 2. Reference for Chronos-3 Base reconstruction with increments | Reduction in combined loss (%) [95% interval] | Tasks with lower loss | Reduction for the first three scores (%) |
|---|---:|---:|---:|
| History copula, independent draws | 15.72 [9.74, 22.10] | 31/31 | 8.32 |
| Calibrated AskTwice, independent draws | 8.65 [4.85, 13.17] | 30/31 | 4.28 |
| Calibrated AskTwice, fixed marginal quantiles | 6.30 [2.43, 10.83] | 25/31 | 1.63 |
| One autocorrelation fitted to the aggregate forecasts | 4.36 [2.22, 6.84] | 31/31 | 1.22 |
| PathFM-300M | 4.08 [1.10, 6.29] | 25/31 | 1.77 |
| Timestral with calibrated AskTwice and fixed marginal quantiles | 1.47 [−0.90, 3.81] | 20/31 | 0.20 |
| The same reconstruction without increments | 0.10 [−0.13, 0.33] | 17/31 | 0.25 |

The largest reduction relative to PathFM concerned first passage, which is the time of the first observation above the maximum of the most recent observed horizon. The reduction was 9.30% [5.04, 13.71]. However, a direct estimate follows from the probability that the maximum up to each time exceeds the threshold. We used monotone regression on the available prefix probabilities and interpolated between forecast times. The advantage of the reconstructed paths fell to 0.53% [−0.66, 1.93] against this direct estimate.

The direct Chronos-3 forecasts also yielded lower CRPS for the maximum and sum. Reconstruction increased these scores by 1.46% and 1.29%, respectively. Against calibrated AskTwice with fixed marginal quantiles, the improvement in maximum CRPS was 20.67% across the 31 tasks. It fell to 4.93% when we excluded LOOP Seattle, SZ Taxi and solar, the three sources that contributed most to the earlier result. The combined loss improved by 2.32% under this exclusion. The [control specifications](BASELINES.md) distinguish the [Ask Twice](https://arxiv.org/abs/2612.23306) and [history copula](https://arxiv.org/abs/2510.02224) reimplementations from the original software.

## Can a learned model supply the missing forecasts?

We fitted one network with 2,081,940 parameters to predict quantiles of sums, maxima, minima and largest absolute changes. The inputs describe forecast quantiles of levels and signed changes, recent observations and the forecast interval. The network received forecasts from three frozen models. Development used simulated series and the M4 hourly collection in chronos_datasets. We selected epoch four of twelve by validation quantile loss. Validation used separate simulated series and separate M4 series. SENSE and the public evaluation windows supplied no training examples for this network.

Table 3 compares each model with calibrated AskTwice on the **same model**, with 32 fixed marginal quantiles for the reference. The second column allows the reconstruction to revise the marginal quantiles. The third retains their values and uses only the ranks of the reconstructed paths. Positive numbers indicate lower combined loss across the 31 tasks.

| Table 3. Forecast model | Revised marginal quantiles (%) | Original marginal quantiles (%) [95% interval] |
|---|---:|---:|
| Chronos-2 | −2.20 | 0.50 [−0.35, 1.33] |
| Timestral-209M | −3.97 | 0.69 [−0.04, 1.63] |

Allowing the learned forecasts to change the marginal quantiles increased the combined loss on both models. Restoring the original quantiles recovered most of the loss. Neither model produced the intended double digit improvement. On SENSE, adding the learned ramp forecast to the native Chronos-3 aggregates also increased ramp CRPS from 11.191 to 11.329. We tested one architecture and one training run. These results concern this prototype.

## What changes in hospital electricity forecasts?

Table 4 compares predictions at 77 metered sites in 18 trusts, from 5 August 2025 to 8 May 2026. All 18,535 eligible site days had 64 complete earlier days from the same site by the forecast origin. We used the last observation available at 16:30 and omitted the 15 intervening half hours from the forecast before scoring the next 48. We weighted sites equally. A separate comparison across all three forecast models used 2,048 of these days. It does not add independent evidence.

The first three columns express CRPS in percentage points of earlier mean half-hourly import at each site. Duration counts half hours at or above 90% of the realised or simulated daily maximum. Timing refers to the first occurrence of that maximum. Both scores use half hours. The last column gives the percentage of the reduction attainable with perfect foresight that a simulated battery achieved. Higher values are preferable only in this column.

| Table 4. Method | Half hour | Daily peak | Largest change | Duration | Timing | Reduction captured (%) |
|---|---:|---:|---:|---:|---:|---:|
| Historical rank shuffle | 9.015 | 16.860 | 16.141 | 2.788 | 3.475 | 54.79 |
| Calibrated AskTwice, fixed marginal quantiles | 9.015 | 16.447 | 12.964 | 2.536 | 3.425 | 54.84 |
| One fitted autocorrelation | 9.015 | 15.852 | 11.737 | 2.583 | 3.446 | 54.23 |
| Rescale paths to daily extrema | 9.910 | 14.749 | 12.270 | 2.681 | 3.577 | 55.50 |
| PathFM-300M | 9.246 | 15.263 | 10.980 | 2.419 | 3.319 | 55.14 |
| Reconstruct from aggregate forecasts | 8.990 | 14.854 | 11.191 | 2.364 | 3.363 | 56.48 |
| Add forecasts of absolute changes | 8.993 | 14.841 | 10.569 | 2.356 | 3.341 | 56.45 |
| Use learned forecasts of absolute changes | 8.997 | 14.865 | 11.329 | 2.365 | 3.350 | 56.63 |

Peak duration requires the number of observations near the maximum, which is unknown at issue time. Reconstruction with increments reduced duration CRPS by 12.12% [9.64, 14.85] against rescaling to the daily extrema. The reduction against PathFM was 2.58% [0.61, 4.53]. Timing CRPS increased by 0.66% [−0.39, 1.73] against PathFM. Forecasts of duration and timing therefore provide limited evidence for a general advance over a model that already produces paths.

We also simulated a battery that could discharge at 20% of mean import for two hours. It started full and received no charge during the day. Each forecast selected one of 64 ceilings to minimise the mean peak after discharge across its paths. The controller then discharged against the actual sequence. Reconstruction with increments increased the share of the attainable reduction by 1.31 percentage points [0.58, 2.07] against PathFM. Adding increments to the same reconstruction changed this share by −0.04 points [−0.47, 0.44]. The calculation describes a hypothetical operating rule and provides no estimate of hospital expenditure or emissions.

Across 1,497 complete days for 12 trusts with several sites, we compared two ways to combine the same site paths. Pairing by past simultaneous errors reduced CRPS for the peak of simultaneous import by 0.09% [−0.20, 0.64] against independent pairing for reconstruction with increments. This result applies to the 71 observed sites in these trusts. The [trust analysis](TRUST.md) gives the assumptions and comparisons for 15 methods.

## What does the mathematical result establish?

The exact distributions of sums and extrema can leave the distribution of changes undetermined. On five equally spaced levels, even exact distributions of the two observations, their sum, maximum and minimum can leave the probability of a change of at least three units between 20.0% and 38.4%. Over four steps, even the distributions of all adjacent absolute changes can leave uncertainty about the largest change. The [derivation and finite examples](PROJECTION.md) give the dimension of this ambiguity and sharp bounds on the small grids. The bounds apply to those examples. We did not solve an exact programme over all 48 hospital observations.

We also tested a projection that makes the distributions of adjacent minima and maxima compatible with the step distributions. It reduced their combined CRPS by 0.035% on the common grid across 23,537 complete site days. The grid approximation itself increased the score from 8.9055 to 9.9350. After projection it was 9.9316, still 11.52% above the original forecast. The guarantee covers the weighted score of the included distributions on the chosen grid. It does not extend to an individual outcome, to the sampled paths or to the separate numerical reconstruction in Tables 1–4.

A further simulation used 384 independent histories per process and 32 future paths drawn from the true conditional law for comparison. On a noisy sawtooth process, the ramp score fell from 3.14 to 1.25 when we supplied the additional query, against 1.14 for the direct query and 0.35 for samples from the true law. For random switches the corresponding scores were 3.36, 2.67, 2.61 and 1.70. The additional information helps when the magnitude of a jump is hard to infer from levels. These experiments also show how much uncertainty the additional query still fails to represent.

## Interpretation and limits

The comparisons are retrospective. The 95% intervals describe variation across the observed sources or sites and dates. They do not account for the choice of direction after earlier experiments. Public intervals resample 17 data sources with their resolutions intact, or six sources in the additional comparison. Clinical intervals use common exponential weights for each trust and each 14 day period with 3,999 paired draws. The [reproduction notes](REPRODUCE.md) give the aggregation rules and checks.

I would retain the exact information result and the direct query as controls for future work. A stronger case for reconstruction would require a decision that genuinely needs the order of events and a reproducible gain over both a dedicated path model and a direct forecast where one exists. The evidence here does not justify a full benchmark campaign or a manuscript revision.

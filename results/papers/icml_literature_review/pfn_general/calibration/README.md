# Updating probabilistic forecasts of levels and changes over time

[Five-page research brief](brief.pdf) · [Results and proofs for Gaussian forecasts](theory.md) · [Limits for a finite set of paths](resolution.md) · [Earlier experiment](../README.md) · 18 December 2026

**Research decision.** The strongest question is how much information about changes over time survives a revision to the forecast at each time. The mathematical results establish two distinct ways to lose this information. A better forecast for each period can suppress genuine variation. A finite set of allowed values can force jumps where there should be none. The experiments support a method for users who must keep the supplied values. For users free to choose any forecasts, the gains over the original path model and simpler alternatives are small or uncertain.

## What we learned

1. **More information about the level need not give any information about changes.** In a Gaussian model, revealing a common level gives more accurate distributions at every time. Ordinary rank matching can then shrink every change by the same factor. A 10% reduction in marginal CRPS increased CRPS for the largest change by 15.9% across 48 periods and 35.6% across 288 in simulation. The [derivation](theory.md) gives the limiting score and coverage, an exact update for a single Gaussian signal, a counterexample for multiple signals and the population optimum of a penalised assignment problem.
2. **The exact values permitted at each time can impose an error on any assignment.** For a process with a constant speed and random starting phase, we bound CRPS for the maximum rate and for displacement. A construction that permits one value anywhere within each probability interval can recover the exact speed with far fewer paths. The [second derivation](resolution.md) distinguishes this increase in sampling frequency from a longer forecast horizon.
3. **Weather information has different value for different targets.** With the same forecaster, meter history and calendar, switching from typical to issued temperature reduced the error of daily totals by about 11% and of individual changes by about 0.5% in both SENSE periods. The added benefit of the assignment procedure in this comparison was small. The results describe predictive information, with no causal interpretation.

## Evidence from public forecasts

We used [fev-bench](https://github.com/autogluon/fev/blob/v0.10.0/benchmarks/fev_bench/tasks.yaml) forecast origins from 31 univariate tasks in 17 source families. The 1,984 cases include 64 eligible series and forecast origin combinations chosen at random per task. The first 24 tasks used to develop the column update are separate. These 31 tasks had appeared in previous exploratory studies. The comparisons use selected cases and our own scores. We did not audit pretraining overlap on public data.

Each forecaster used at most 2,048 historical observations and the complete horizon of 5 to 288 periods, without covariates. [PathFM-125M](https://arxiv.org/abs/2610.22358) generated 64 paths with stratified sampling and one parallel step. We randomly permuted the paths once per task and used nested subsets. Chronos-3 Base supplied 25 quantiles between 0.5% and 99.5%. Linear interpolation at the midpoint probabilities for each ensemble size gave the values to assign. For the capped forecasts we limited these values to the 5th and 95th percentiles. The term full range denotes the original interpolation, without extrapolation.

Table 1 reports the percentage reduction in CRPS for the largest absolute difference between consecutive observations. Each comparison uses the same cases and the same number of paths. Positive numbers favour the penalised assignment. The estimates in brackets are paired 95% intervals.

| Paths | Relative to rank matching | Relative to rank matching, both capped | Relative to original PathFM, full range |
|---|---:|---:|---:|
| [16](public_16_scores.csv) | 18.37 [10.92, 25.59] | 8.40 [3.54, 14.03] | −0.83 [−3.72, 1.30] |
| [32](public_32_scores.csv) | 22.30 [14.31, 29.79] | 6.25 [2.60, 10.40] | 0.23 [−2.53, 2.67] |
| [64](public_64_scores.csv) | 26.20 [16.29, 35.42] | 4.40 [1.97, 6.96] | 0.79 [−1.87, 3.35] |

With 32 paths, the revised marginals lowered CRPS for individual times by 3.36% [0.25, 6.34] relative to PathFM for **every** full range assignment. Ordinary rank matching raised the error of the largest change by 28.40%. Penalised assignment recovered most of the loss and beat rank matching on 24 of 31 tasks. Relative to PathFM it reduced the mean CRPS of signed changes by 1.35% and increased peak CRPS by 5.65%. In the [nested horizon analysis](horizons.csv) of 512 cases from eight tasks, we kept the forecasts fixed. The difference in the error of the largest change under rank matching relative to PathFM grew from 1.49% lower for the first two periods to 34.23% higher for the first 96. Five source families supply these data.

**What explains the loss?** The public rank forecasts overpredicted the largest change by 21.84% on average, with equal task weight on log ratios of mean predicted to mean observed changes. The Gaussian mechanism in the first result predicts the opposite direction. The finite ensemble result demonstrates a possible source of overprediction. Capping the tails changes the magnitude and even the sign of the [forecast bias](public_32_diagnostics.csv). Neither experiment identifies a unique mechanism for the public and hospital results.

## What the alternatives establish

* The [initial plan](protocol.md) includes six column sweeps with penalty four. This version reduced the largest change score by 20.02% relative to full range rank matching at 32 paths. We subsequently added [two sweeps over pairs of paths](optimality/README.md). Dynamic programming solves each pair exactly. The additional reduction over six column sweeps was 2.86% [−0.03, 7.82]. The [hardness proof](theory_aux/assignment.md) concerns global optimisation of the integer problem. The [literature assessment](related.md) identifies precedents for the penalty, assignment and calibration. Priority for the combined claims remains open.
* An [adaptation](ask.py) of [AskTwice](https://arxiv.org/abs/2612.23306) used a second Chronos-3 Base forecast of signed increments, three quantile widths for dispersion, a Hermite expansion for correlation calibration and a Student copula with eight degrees of freedom. We report its own draws and the induced ranks on our prescribed marginal values separately. Against the latter, penalised assignment reduced CRPS for the largest change by 17.49% [11.21, 23.72] at 32 paths, or 6.42% [3.07, 9.96] with capped values. This is a local implementation on custom tasks.
* [Interval assignment](resolution.md) allows one value per probability interval. It reduced CRPS for the largest change by 1.17% relative to PathFM at 32 paths and by 0.17% relative to a Gaussian filter on the corrections. The second interval includes zero. We also [varied the number of paths and capped the tails](interval_checks.py). These comparisons followed inspection of the fixed value results.
* [Classical path forecasts](template/README.md) include ridge and seasonal errors from completed periods. The advantages of assignment over rank matching diminish with capped tails. [Distributional bounds](theory_aux/README.md) determine what changes are forced by supplied marginal quantiles alone. They rarely force a revision at individual thresholds. An admissible bound at each threshold need not correspond to a single joint law.

## What the SENSE data add

We used the licensed SENSE electricity records for 77 clinical sites in 18 NHS trusts in England. Forecasts issued at 16:30 local time cover the next local day. We required 48 observed half-hours, excluded clock changes and required 28 earlier completed eligible days per site for a dependence estimate. At each half-hour we ranked forecast errors on their probability scale over those 28 days, paired by date. Chronos-3 Large used up to 32,768 previous readings, a bank holiday indicator and 13 quantiles from 5% to 95%. We interpolated 28 midpoint values with constant tails.

Table 2 compares forecasts using typical temperatures with those using issued ECMWF IFS control forecasts from TIGGE. The comparison replaces both the past and future temperature series and keeps the original ranks. The [source code for temperature](../../../../../code/scripts/hospital_forecast_v2/weather.py) uses a 31-day seasonal window for each site and half-hour, omitting the target year from June to May. The earlier comparison can use later years to estimate typical conditions. Both periods cover the same sites. They are sensitivity analyses with repeated observations.

| Target | [June 2024 to May 2025, 23,701 site-days](early_tempclim_temp_scores.csv) | [June 2025 to 8 May 2026, 21,240 site-days](nhs_tempclim_temp_scores.csv) |
|---|---:|---:|
| Daily total | 11.11 [8.50, 13.86] | 11.54 [8.55, 14.93] |
| Daily peak | 7.28 [5.30, 9.72] | 7.31 [5.16, 9.85] |
| Half-hourly imports | 6.37 [4.91, 8.14] | 6.64 [5.06, 8.61] |
| Largest absolute change | 1.73 [0.75, 3.02] | 2.23 [1.22, 3.59] |
| Individual signed changes | 0.50 [0.35, 0.71] | 0.58 [0.41, 0.80] |

The additional gain in the largest change score from penalised assignment over ordinary rank matching was 0.24% [−0.16, 0.63] and 0.14% [−0.31, 0.58] in the two periods. Re-estimating the ranks from issued temperature forecasts gave similar results. We also compared [meter history with the calendar](nhs_none_flag_scores.csv) and [the calendar with temperature](nhs_flag_temp_scores.csv). The [mean revisions](revisions.csv) compare the squared size of the forecast revision with the realised reduction in mean squared error. These are diagnostics of the information content of the revision.

The [separate comparison of two forecasting models](nhs_cross_scores.csv) uses the [original PathFM subset](../methods.md) of 1,540 site-days. Relative to rank matching with Chronos-3 Base, the largest change score fell at 73 of 77 sites. The overall reduction was 32.12% [28.15, 38.22]. The reduction relative to PathFM was 3.10% [−1.02, 5.97]. The gain over matched rank forecasts fell to 4.64% [1.90, 9.12] with capped tails and 2.39% [−0.22, 5.34] with Chronos-3 Large and issued temperature. Changing the forecast supplier also changes context length and quantile range.

## Scoring and reproduction

[Evaluation code](evaluate.py) computes empirical CRPS using all pairwise distances, including the diagonal, for the delivered distribution. The average over periods and the total give identical relative scores at a common horizon. We divide public series by their mean absolute historical value and use the existing site scale for SENSE. Within each task or site, we average over cases before taking score ratios. A gain of \(100(1-\exp(\operatorname{mean}\log(L_{\rm method}/L_{\rm reference})))\) gives equal weight to each task or site. A variogram score in the extended comparisons is a separate diagnostic.

The paired intervals use 2,999 sets of exponential weights shared within public source families or NHS trusts. We also apply common weights to 14-day periods in the hospital data. The nested horizon comparison uses 4,999 draws. Intervals exclude uncertainty in the selection of tasks, methods and outcomes. Central coverage columns record empirical ranks in the interval from 0.1 to 0.9 with randomised ties. Discrete ensemble ranks alone do not establish calibration. The comparisons are exploratory, including the use of 32 paths in the summary.

Run within this folder. The first block checks aggregate results without access to any raw SENSE data. A C++17 compiler is required for the assignment scripts. The remaining experiments use the local data, models and paths described in the [earlier methods](../methods.md). Only aggregate SENSE results are saved here.

~~~bash
export V="$PWD/../../../../../.venv/bin/python"
export PYTHONPATH="$PWD/.." CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$V" -B verify.py
"$V" -B ask.py
for script in normal growth population resolution
do
    "$V" -B "$script.py"
done
~~~

If the public forecast cache is absent, [public_inputs.py](public_inputs.py) uses the contexts from [pub_data.py](../../../../../code/scripts/icml_scout/pub_data.py) with the public task definitions linked above. It reads local model weights only. Set CALPUBLIC to change the temporary forecast directory and PATHFM_ROOT to the local PathFM installation and samples. No hospital data enter these commands.

~~~bash
CUDA_VISIBLE_DEVICES=0 "$V" -B public_inputs.py paths
CUDA_VISIBLE_DEVICES=0 "$HOME/fm-envs/chronos3/bin/python" -B public_inputs.py margins
~~~

To repeat the comparisons, regenerate the figures and compile the research brief, use the following commands. The hospital and interval comparisons require the licensed local archive.

~~~bash
for script in benchmark horizons nhs nhs_paths intervals interval_checks verify charts
do
    "$V" -B "$script.py"
done
pdflatex -interaction=nonstopmode -halt-on-error brief.tex
~~~

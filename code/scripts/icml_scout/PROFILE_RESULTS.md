# What can an earlier holiday tell us about a new site?

Private research note, 18 December 2026. This is a retrospective extension of the [first holiday study](EVENT_TRANSFER.md). No results in this note enter the current manuscript.

## Research decision

The electricity forecasts contain evidence that Chronos uses the relationship between the ordinary week and the holiday at another site. That finding alone does not establish a useful method for choosing examples. Four randomly chosen sites and four sites with similar profiles gave almost the same score on SENSE. Once a site had one previous holiday of its own, the benefit of adding other sites was uncertain. We would retain the comparison as a diagnostic and would not base a new submission on profile matching.

## Forecast task

The [data sources and eligibility criteria](EVENT_TRANSFER.md#question-and-design) give 815 site-days at 77 SENSE sites in 18 trusts over 12 English public holidays, 640 customer-days at 64 Portuguese electricity customers over 10 holidays and 2,261 sensor-days at 323 Seattle traffic sensors over seven holidays. We use the first 64 customers in a fixed hash order from a larger public panel. The Seattle task uses public fev data with a separate forecast protocol. We also examined [M5 retail sales](PRICE_EVENTS.md) in a separate experiment.

At midnight we predict the next 48 half-hourly readings. At the target, the last seven days contain no public holiday. Earlier holidays can be available elsewhere in the panel. Each example consists of an ordinary week followed by a holiday. We divide both parts by the mean reading in that week. We reorder the days in the ordinary week so that each weekday lines up with the same weekday at the target. For a four-example forecast, Chronos sees five histories. Only the four earlier holidays have observed values in the forecast interval. Crucially, every example ends before the target date.

The calendar forecast uses the same Chronos model and the same week of local readings. It assigns weekends and the holiday the same label. The profile match uses the nearest four distinct units by Euclidean distance on two-hour averages of the weekday profile, Saturday and Sunday. To give the forest and Chronos access to the same eligible examples, we divide groups into four folds. All earlier holidays from the target fold are excluded. The groups are trusts on SENSE, individual customers in Portugal and individual sensors in Seattle. The earlier pilot excluded the target group only. This explains small differences in the scores.

We report marginal continuous ranked probability score (CRPS), averaged within each day, then within each unit, then over units. The unit is 1% of the mean reading in the previous week. Lower values are better. The reported gains are percentage reductions in the overall score. The intervals are the central 95% of 2,000 paired reweightings with independent exponential weights on groups and dates. These are exploratory intervals conditional on the forecasts and the sampled examples. They omit method selection and dependence between nearby sensors. Many sites share the same holiday, which limits the information about new events.

## Comparing forecasts for the first holiday

Table 1 compares forecasts when the target supplies just one ordinary week. Unless specified, the model is Chronos-3 Base. With the full week, the equal mixture of the local calendar forecast and the matched forecast reduced CRPS relative to the calendar by 9.8% [6.1, 14.1] on SENSE and 7.7% [2.5, 12.4] in Portugal. In Seattle the reduction was 0.7% [−9.2, 9.2]. The mixture averages predictive distributions. Both forecasts receive half the probability mass.

**Table 1. Mean CRPS on the full sample.** For random donors the table gives the mean score of four independent selections. The equal mixture uses two forecasts. The forest uses earlier examples and the half-hourly profiles at the target. It receives the same eligibility restrictions as Chronos.

| Forecast | SENSE | Portugal | Seattle |
|---|---:|---:|---:|
| Local calendar | 9.214 | 10.383 | 5.076 |
| Distributional forest, equal mixture of two specifications | 10.021 | 12.058 | 5.453 |
| Four random examples | 8.451 | 10.330 | 6.054 |
| Four profile matches | 8.407 | 9.617 | 5.773 |
| Four profile matches and the calendar label in one call | 8.387 | 9.463 | 5.721 |
| Equal mixture of calendar and matched forecasts | 8.315 | 9.583 | 5.040 |

Relative to the four random examples, profile matching reduced CRPS by 0.5% [−10.8, 5.9] on SENSE, 6.9% [−0.1, 16.0] in Portugal and 4.7% [−4.5, 13.0] in Seattle. Chronos with matches improved on the forest by 16.1% and 20.2% on the two electricity panels. That comparison combines the choice of examples with a change of forecaster. It cannot establish the contribution of matching.

The [forest](profile_forest.py) fits separate distributions to normalised levels and to deviations from the local weekend after adjustment for the variability of the week. Each fit uses 24 trees with a minimum of 24 observations per leaf and draws four outcomes from each selected leaf. The equal mixture of the two forests covered 78.6%, 80.2% and 66.2% of readings in the central 80% interval. The corresponding figures for the matched Chronos forecast were 76.4%, 76.5% and 61.9%. No recalibration used the evaluation outcomes.

We compared direct forecasts with 15 [adaptations](profile_signature.py) of [Event Signature Transfer, equations 1–3](https://arxiv.org/html/2609.23074v1#S2). We estimate the difference between each donor holiday and a background forecast, then apply those differences to the local quantiles. The backgrounds are a daily seasonal pattern with linear trend, the mean weekday and the mean weekend. For the weekend comparison the starting forecast already has the weekend label. The other comparisons start with unlabelled readings. We use full or half strength, additive or proportional changes and a mixture of the four additive forecasts. We retain all 48 steps, use zero delay, omit smoothing and set a floor of 0.001 for logarithms. These choices adapt the published scenario method to multiple donors. Even the best score among the 15 variants in hindsight exceeded the local calendar score in each panel (9.652, 11.037 and 5.975).

## Separating the choice of site from the information in each example

The first shuffle replaced holiday outcomes with outcomes drawn from other eligible units on the same earlier date. The matched forecast reduced CRPS by 23.8% on SENSE and 32.7% in Portugal relative to that shuffle. This also changed the set of outcomes presented to the model. The more informative experiment in Table 2 fixes both sets of readings.

For each query we draw one earlier date uniformly, then select four sites on that date. We supply the four ordinary weeks and the four normalised holidays together. The comparison rotates only the four holiday trajectories. Each of the three nonzero rotations assigns a different holiday to every history. Across the three rotations, each history receives every incorrect outcome exactly once. We score each forecast separately before averaging the scores.

**Table 2. Effect of preserving the correct links within a fixed set of examples.** Each row uses the same four histories and the same four outcomes. Positive values favour correct pairing. Reassignment is a diagnostic control. The local calendar and unaltered random examples in Table 1 are the relevant alternatives for use in practice.

| Panel | Site selection | Correct | Reassigned | Reduction in CRPS, % [95% interval] |
|---|---|---:|---:|---:|
| SENSE | Random | 8.507 | 9.760 | 12.8 [7.3, 19.4] |
| Portugal | Random | 10.181 | 11.841 | 14.0 [5.8, 22.1] |
| Seattle | Random | 6.478 | 5.784 | −12.0 [−21.3, −4.7] |
| SENSE | Similar profiles | 8.193 | 8.450 | 3.0 [−0.4, 6.8] |
| Portugal | Similar profiles | 10.859 | 11.140 | 2.5 [−4.2, 10.1] |
| Seattle | Similar profiles | 6.507 | 5.924 | −9.8 [−14.7, −5.9] |

On SENSE correct pairing of randomly selected examples lowered the score at 65 of 77 sites, in 16 of 18 trusts and on all 12 dates. In Seattle correct pairing lowered the score on only one date. There, the central 80% interval covered 59.4% of observations with correct pairs and 78.0% after reassignment. The reduction of 0.694 points under reassignment preceded any averaging of predictive distributions. Combining the three reassigned distributions reduced the score by a further 0.100 points. This separates the change due to the inputs from the change due to averaging. It cannot isolate the role of interval width.

The [risk decomposition](PAIRING_THEORY.md) explains why this reversal is possible. A forecaster that uses all the conditional information optimally cannot benefit in expectation from random reassignment. A fixed model can benefit if the change in inputs reduces its error by more than the value of the information lost. The comparison cannot identify the effect of a public holiday on electricity use.

## History at the target

We used two distinct checks to determine whether the information at the target explains the gains. The first removes both weekend days from every ordinary week. The second keeps the full week and supplies previous local holidays.

In the first check the dates, eligibility and score denominators remain fixed. Chronos sees only weekdays. Imputation, normalisation and selection use those weekdays alone. We first removed the weekend positions entirely. This compressed the timeline to 240 readings and gave gains for matched over local forecasts of 46.1%, 3.6% and 29.2%. We then preserved the 336 positions and masked the weekend readings with missing values. We also imposed the same four group folds as the forest. The revised differences in Table 3 therefore reflect both changes in the design.

**Table 3. Reduction in CRPS with four matched examples when weekend readings are masked.** Each column changes the comparison forecast. Large differences relative to local forecasting include the information about the holiday supplied by the examples.

| Panel | Relative to the local forecast | Relative to the forest | Relative to random examples |
|---|---:|---:|---:|
| SENSE | 47.95% [38.7, 55.9] | 14.0% [6.1, 20.7] | 12.2% [6.0, 18.3] |
| Portugal | 7.9% [0.5, 15.3] | 13.8% [6.6, 23.0] | 1.6% [−4.8, 7.4] |
| Seattle | 34.2% [8.0, 50.1] | −0.4% [−9.6, 8.5] | 7.9% [−4.7, 18.8] |

When one previous local example was available, we compared that example and a calendar label with the same example and four matched sites. This retains 812 of 815 SENSE cases and every public case. The gains were −0.4% [−8.3, 5.0], 7.5% [−0.2, 14.2] and 5.9% [−4.7, 13.1]. With the calendar label omitted from both arms, adding four matched sites to the one local example gave 0.7% [−10.3, 9.3] on SENSE and 6.8% [0.9, 14.4] in Portugal. These two contrasts answer different questions.

Finally we restricted all histories to the preceding 365 days, or the available earlier days for Seattle. We averaged the aligned ordinary weeks and corresponding holidays across eligible events within the target site, and separately across the other folds. For 11 SENSE queries without an eligible local example we substituted the other-fold average. Table 4 includes those cases. A separate table in the output directory gives the comparison restricted to prior local examples.

**Table 4. CRPS with a fixed maximum lookback.** The compressed forecasts require historical records to calculate their inputs. A shorter input to the model does not shorten the historical period required.

| Input | SENSE | Portugal | Seattle |
|---|---:|---:|---:|
| Most recent local example | 7.714 | 9.900 | 6.454 |
| Local example with closest profile | 7.331 | 9.327 | 5.973 |
| Mean local example | 7.264 | 9.089 | 5.675 |
| Mean local example and mean example from other folds | 7.031 | 9.130 | 5.627 |
| Continuous history with holiday labels | 6.842 | 7.653 | 5.079 |

Relative to continuous history, the two averages increased CRPS by 2.8% [−3.8, 10.4] on SENSE, 19.3% [8.1, 34.7] in Portugal and 10.8% [1.7, 22.0] in Seattle. We find no basis for a claim that the compressed input can replace continuous history.

## Why the number of dates matters

The [mathematical analysis](PROFILE_MINIMAX.md) concerns empirical distribution forecasts from fixed groups in a balanced panel. Let B measure how much the true distributions differ between profiles, and let V be the mean squared error in the estimated differences. Matching improves expected CRPS over pooling exactly when B exceeds V. The component of V due to differences in how groups respond to a common date decreases with the number of dates. Collecting additional units on those same dates cannot eliminate it.

In a [controlled experiment](PROFILE_RISK.md), we fixed the marginal variance and changed the proportion of date effects that differed between profiles. With 256 units per profile, four dates and a weak profile signal, the expected gain from matching changed from 0.00384 to −0.00299 CRPS units. Even with infinitely many units the expected loss was 0.00244 in the second case. The simulated model follows the assumptions of the proof. Neither the independence of dates nor the fixed profile groups are established for the three observed panels.

The [finite panel experiment](profile_budget.py) samples up to 32 eligible donors observed on each of the most recent eight qualifying dates, or fewer dates when necessary. We divide these units into equal groups by the average difference between weekdays and weekends in their ordinary weeks. The target supplies that contrast for one week. We integrate exactly over subsets of the selected panel, conditional on its membership. This comparison excludes the target group, with no additional fold exclusion.

With one observation per group, restricting the empirical distribution to the matching group raised CRPS by 20.6%, 28.7% and 20.0%. This also halves the number of observations in the forecast. On the full panel, the gains were 8.4% on SENSE, −1.7% in Portugal and 5.9% in Seattle. After subtraction of the mean local weekend profile, the corresponding gains were −0.04%, 0.22% and −3.93%. The estimated shrinkage weight improved on full matching of levels by 0.10% on SENSE, 1.44% in Portugal and 0.17% in Seattle. The estimator averages the pair calculations over independent assignments of rows across the two groups. Thus two units in different groups may have the same row number.

A separate comparison keeps eight observations per matched forecast. Balancing the counts of units and dates reduced CRPS relative to uniform sampling of eight distinct cells by 1.5%, 2.3% and 1.7%. When every observation has the same chance of selection under both designs, the expected difference in CRPS units depends only on distances between donor observations. Agreement across target sites can therefore arise without any predictive information about their outcomes.

For [Chronos](profile_layout.py), we also distributed the same 16 examples across four requests. Each request contained four observations from the same unit, four from the same day, four from distinct units and days, or a random subset. The first 646 Seattle cases used two requests of two examples because fewer than four dates were available. Relative to random groups, distinct units and dates lowered the mean score of a single request by 2.23%, 0.92% and 2.16%. After combining all predictive distributions the differences fell to −0.09%, 0.56% and −0.36%. Every interval for the combined forecast included zero.

## Replication across models

We repeated the comparison for each of three cached checkpoints and three new draws of examples. For every query, the forecast with incorrect links uses a uniformly sampled permutation from the nine permutations that preserve no original pair. We average scores across draws before the paired reweighting. The direction of the comparison was the same in all three draws for every combination of model and panel. The interval included zero for Chronos-2 on the seven Seattle holidays.

Table 5 separates the comparison with incorrect links from the comparison with a calendar that is available at the time of forecast. On the first two panels the model can make use of the links even when the examples add little or no value over the calendar. No model showed a clear improvement over the calendar on all three panels.

**Table 5. Percentage reductions in CRPS [95% intervals].** The first column compares four correct examples from one earlier date with the same four reassigned examples. The second and third columns compare the correct examples and a single average example, respectively, with the local calendar for the same model. The average example uses every eligible earlier site-day outside the target fold. It changes both the source data and the way they enter the forecast. All comparisons are within a checkpoint. Chronos-2 uses 21 native quantiles and both Chronos-3 models use 103.

| Panel and model | Correct relative to reassigned | Correct relative to calendar | Average relative to calendar |
|---|---:|---:|---:|
| SENSE, Chronos-2 | 23.0 [15.9, 28.3] | −2.2 [−10.6, 4.5] | 8.3 [3.7, 13.4] |
| SENSE, Chronos-3 Base | 11.7 [7.3, 16.4] | 7.0 [0.0, 13.5] | 12.8 [6.9, 19.2] |
| SENSE, Chronos-3 Large | 14.9 [9.9, 20.2] | 14.2 [7.4, 21.6] | 21.9 [15.0, 30.3] |
| Portugal, Chronos-2 | 23.3 [12.2, 32.9] | −12.3 [−22.5, −5.8] | 2.0 [−11.6, 16.1] |
| Portugal, Chronos-3 Base | 12.8 [4.9, 21.1] | −0.1 [−14.0, 11.4] | 7.9 [−10.1, 19.3] |
| Portugal, Chronos-3 Large | 14.0 [4.6, 23.7] | −8.3 [−26.6, 3.0] | 5.4 [−11.2, 14.9] |
| Seattle, Chronos-2 | −6.8 [−18.2, 2.5] | −32.7 [−78.0, −3.5] | −3.5 [−23.8, 9.2] |
| Seattle, Chronos-3 Base | −10.8 [−18.8, −4.1] | −26.1 [−45.9, −16.7] | −8.9 [−27.2, 5.1] |
| Seattle, Chronos-3 Large | −8.9 [−15.1, −3.6] | −25.0 [−36.3, −15.3] | 0.3 [−12.4, 12.8] |

On SENSE, the mean example reduced CRPS from 9.969 to 7.783 with Chronos-3 Large. The same comparison gave 10.195 and 9.641 in Portugal and 5.196 and 5.183 in Seattle. The local calendar score on SENSE was higher for the Large model than for the Base model. Thus the 21.9% gain measures an improvement relative to a weaker local calendar forecast. With the number of examples held at four, averaging the inputs for Chronos-3 Base actually raised CRPS by 8.8% on SENSE for random sites from one date. The gains with the full pool cannot be attributed to averaging alone.

## Reproduction and scope

The [initial study](EVENT_TRANSFER.md#reproduction) describes the source files, preprocessing and required caches. The scripts use an existing local SENSE panel, the UCI ZIP, cached fev datasets and local model weights. The raw SENSE check rebuilds the clinical sample from the authorised records and compares all empirical profile scores. The four-fold experiment computes forest forecasts in a CPU subprocess, checks the identities of all inputs across environments and passes the losses through a local pipe. Individual predictions are never written to the output directory. The scripts retain [aggregate tables](../../../results/experiments/icml_scout/transfer/) locally.

Run the initial study before the following commands. The final check also reads the earlier continuous-history scores. The separate replay changed the SENSE score by less than 0.00008 points and agreed to three decimal places. The two runs use different batches. No model or threshold was selected on the basis of that difference.

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
folder=code/scripts/icml_scout
for script in profile_events profile_forest profile_budget profile_risk price_events profile_weekday
do
    .venv/bin/python -B "$folder/$script.py"
done
.venv/bin/python -B "$folder/profile_events.py" --raw --source sense
"$HOME/fm-envs/chronos3/bin/python" -B "$folder/profile_weekday.py" --gpu
for script in profile_layout profile_support profile_pairing profile_memory profile_signature profile_replication
do
    "$HOME/fm-envs/chronos3/bin/python" -B "$folder/$script.py"
done
.venv/bin/python -B "$folder/profile_audit.py"
.venv/bin/python -B -m pytest -q -p no:cacheprovider "$folder/test_profile_events.py"
```

All comparisons are retrospective. The results describe forecasts for observed public holidays and test how a model uses information. They cannot establish a causal response to an intervention. No historic record indicates that a newly commissioned hospital was observed on its first holiday. The experiments simulate an abbreviated local record.

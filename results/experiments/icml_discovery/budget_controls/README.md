# Weekly ramp forecasts under a two-hour energy budget

Can a joint forecast improve the largest absolute change in hourly demand over a week and retain the original peak forecast for every admissible reduction? The [paired scores](paired.csv) cover 2,699 forecasts from 49 load series. All seven panels use the same Chronos-2 hourly quantiles for each comparison. The reduction can vary by hour, subject to a power limit of 20% of mean load over the previous four weeks and a weekly energy limit of two hours at that power. The energy can be spread across the week.

The protected mixture reduced ramp CRPS relative to the single joint forecast selected on validation data on all seven panels and 45 of 49 series. The median reduction across panels was 21.31%. Four paired intervals excluded zero. Against direct scalar forecasts of the ramp, the median reduction was 4.35%. Three intervals favoured the mixture and one favoured the scalar forecast. On ERCOT, the mixture increased CRPS by 27.83% relative to the scalar forecast.

## Paired comparisons

The [task results](tasks.csv) give the selected controls, scores and relative gains. This table reports 100 times CRPS for the protected mixture and paired differences from each selected control with 95% intervals. Negative differences favour the protected mixture. Scores use demand divided by mean load over the preceding four weeks.

| Panel | Series-weeks | Protected | Difference from joint | Difference from scalar |
| --- | ---: | ---: | ---: | ---: |
| GEFCom12 | 110 | 4.049 | −0.343 [−1.207, 0.323] | −0.365 [−2.225, 0.392] |
| GEFCom14 | 20 | 0.564 | −0.446 [−0.936, −0.105] | −0.158 [−0.279, −0.022] |
| GEFCom17 | 160 | 0.993 | −0.268 [−0.524, −0.043] | 0.017 [−0.119, 0.161] |
| ENTSO-E | 120 | 1.389 | −0.398 [−1.301, 0.236] | −0.161 [−0.286, −0.034] |
| ERCOT | 160 | 0.874 | −0.237 [−0.349, −0.127] | 0.190 [0.025, 0.394] |
| Great Britain | 313 | 1.042 | −0.296 [−0.392, −0.205] | −0.006 [−0.042, 0.027] |
| Europe | 1,816 | 0.928 | −0.011 [−0.031, 0.005] | −0.042 [−0.080, −0.014] |

The [summary](summary.csv) also compares the mixture with the original historical error ranks and two other mixtures of five joint forecasts. The median improvement over historical ranks was 33.71%. Against the mixture fitted for ramp CRPS alone, 24 of 49 series improved and all seven intervals covered zero. Against the mixture fitted for peak, mean and ramp CRPS, 28 series improved and only the British interval excluded zero. These results show that peak protection can coexist with competitive ramp accuracy. Differences in proposals and training objectives prevent attribution of score differences to protection alone.

## Design and verification

The [budget calculation](../preserved/budgeted.py) uses the archived static weights in the `joint_fit` row for each task. Its nine proposals keep every hourly empirical distribution fixed and preserve the original residual peak of each trajectory under every admissible schedule. Training gave equal weight to CRPS for the weekly mean and ramp, each divided by its training reference score. The comparison concerns forecasts of demand. It makes no assumption that a particular reduction is achievable at a given facility.

The [five fev panels](../neural_load/README.md) and [two national panels](../extended/README.md) use the original chronology. Within each panel, the final fifth of prior weekly origins determined the best of 16 single joint forecasts and the best of three scalar recalibrations by ramp CRPS. The script checks the archived selections against the validation minima and refits the scalar models with all eligible training weeks. The scalar models describe the ramp alone. A separate pairwise calculation from the recovered atoms and their probability masses agrees with scalar CRPS within 10⁻¹⁰ in every case.

Each series has equal weight within a panel. The paired 95% intervals use 3,999 exponential reweightings of shared two-week blocks and independent series weights. The intervals condition on the fitted models and do not adjust for multiple comparisons or exploratory analysis. Each fev task includes only five or ten time blocks. The summaries weight panels equally. The seven panels reuse earlier test dates, so this is a cross-check on existing evaluations.

The [audit](audit.csv) contains 106 checks against archived scores and interval endpoints. The largest absolute discrepancy was below 1.6 × 10⁻¹⁴. The schedule files provide the budget and history scores. The earlier ramp and control files provide the remaining means. Both extended panels also match the reference columns in [the earlier comparison](../extended/paired.csv) wherever available. The static ramp control is only in the individual control files.

## Reproduction

Run in this directory with the study environment, local public data snapshots and a private temporary directory. If the seven original Chronos-2 caches are available, set `RUN_CACHE` to that directory and skip the first two commands. This analysis reused those caches. The optional preparation script calls the original CPU pipelines.

```sh
export RUN_CACHE="$(mktemp -d)"
python -B prepare_cache.py
python -B paired.py
python -B summarize.py
```

By default only aggregate results enter this directory. To support a separate compatibility check, `SAVE_SCALAR=1 python -B paired.py` also stores the selected scalar distributions in the private temporary cache under `{task}_scalar_cdf.npz`. The two arrays have one row per test case and 28 columns. Array `x` contains sorted ramp values in units of historical mean demand. Array `p` contains the corresponding probability masses. Atoms with the same value may occupy multiple columns.

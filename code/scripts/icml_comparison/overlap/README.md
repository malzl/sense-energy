# Random origins and forecast rankings

This retrospective experiment asks whether continued training changes the ranking of two sizes of the same model. Each run starts from an unchanged checkpoint of [Chronos-Bolt Tiny](https://huggingface.co/amazon/chronos-bolt-tiny) or [Chronos-Bolt Mini](https://huggingface.co/amazon/chronos-bolt-mini). The respective parameter counts are 8,652,672 and 21,236,096. The treatment concerns the additional training performed here. The underlying [Portuguese electricity series](https://doi.org/10.24432/C58C86) also appear in the [original Chronos study](https://arxiv.org/html/2403.07815v2). A disjoint continuation run therefore cannot establish that the released model never saw these customers.

## Data

For SENSE the fixed sample contains 23,467 complete site days at 77 sites in 18 trusts from 1 June 2025 to 8 May 2026. For Portugal the sample contains 29,040 customer days in 2014. Of the 323 Portuguese customers who had positive load during the first 90 days of 2012, we use the first 80 after ordering identifiers by a fixed digest. This keeps the number of series close to that of SENSE. The public loader averages each pair of 15 minute readings.

The forecast uses the 336 half hours through 16:30 on the preceding day. The first 15 forecast steps precede the target day. We score the following 48. We require a complete target day, at least 269 observed context values and at least one observation in the last 48 context positions. The eligibility test uses the source panel before we mask clock change days from the model input. Clock change days cannot be targets. All reported within-dataset comparisons use exactly the same observations and scale.

## Continued training

We allocate series to two complementary folds with a fixed seed of 606. Within each trust, both folds receive at least one site when the trust has two or more sites. This provides a same-trust comparison for 71 sites in 12 trusts. The six other sites have only a same-domain comparison. In Portugal the records identify customers but provide no equivalent administrative hierarchy.

Training uses one fold at a time. Each fit draws origins uniformly with replacement from valid half hours after drawing a series uniformly. Each crop contains 336 context steps followed by 64 complete labels. The historical window permits labels in the 672 days through the first issue. The contemporary window permits labels in the 672 days through the last evaluation day. These rolling windows have equal lengths. Earlier days leave the window when the evaluation period enters. Each fit uses one complete window and one site fold. Each model forecasts both site folds. The following table specifies the comparisons for each scored series.

| Condition | Series in continued training | Last possible label |
|---|---|---|
| Disjoint | Opposite fold | First issue |
| Prefix | Own fold | First issue |
| Contemporary | Opposite fold | End of evaluation |
| Full | Own fold | End of evaluation |

The full condition includes the target series and evaluation period in the sampling frame. Random selection determines whether a given reading occurs as a label. For the same model size and seed the full versus prefix comparison holds site membership fixed. The difference between full and prefix also reflects the change in calendar period. To assess how much of this difference accompanies a similar time shift for other sites, we subtract the difference between contemporary and disjoint. This interaction still depends on the assumption that the calendar shift would otherwise have had comparable effects across folds.

We reset the checkpoint for every fit. Three seeds (103, 239, 379) control the crop draws and dropout. Both model sizes use the same origins. For a fixed training fold, both historical and contemporary windows use the same series draws and the same uniform variates over the eligible slots. We retain model scores after one and four nominal passes. One pass draws approximately as many labels as there are half hours in the 672-day window across half of the series. This does not require each reading to occur once. For each pass, all SENSE fits see 19,456 crops and all Portuguese fits see 20,224. Counts round to full batches of 256. All parameters update with AdamW at a constant learning rate of 0.0001, weight decay of 0.01 and gradient norm limited to one. The loss is the native quantile loss. The forward pass uses bfloat16 automatic mixed precision. Evaluation inputs are held on the GPU and scored in batches of 512. We store scores locally and discard model weights.

## Comparators

For SENSE we reuse the project forecasts for long history LightGBM, LEAR, weekly persistence and univariate Chronos-3 Large with a context of 32,768 steps. The script joins these forecasts on site and target start, verifies the issue time and extracts the same nine deciles as for Bolt. The latter model sizes use shorter histories. These comparisons concern the forecasts available to a practitioner and do not isolate model architecture.

For Portugal, LightGBM fits a pooled quantile model for each decile. The training sample covers the 365 days from 366 to two days before the first target, excluding clock changes. The model uses 240 trees per quantile, 63 leaves, a learning rate of 0.05, historical loads, issue day observations through 16:30, time of day, weekday, annual phase and customer index. Targets and load features use the previous seven days as a scale. The models stay fixed throughout the evaluation year.

Portuguese LEAR uses the existing AIC solver from the hospital experiments. It fits one lasso autoregression per customer and half hour over 56, 84, 364 and all earlier complete days. We refit every 28 days, use the issue profile up to 16:30, the preceding two days, the most recent matching weekday and weekday indicators, and average the four predictions. We estimate the deciles of scaled residuals for both LEAR and weekly persistence from 112 prior calendar days excluding clock changes. The last calibration reading precedes the first issue. The Portuguese public control implementations differ from the original SENSE controls in their calibration and refit schedules.

## Inference

The CRPS is exact for a discrete forecast on the nine sorted deciles, with probability 0.15 on each endpoint and 0.10 on each interior value. We divide each daily mean by the historical mean for the same series and multiply by 100. We average scores across seeds and days before taking the equal-weight mean across series. A negative difference favours the first forecast.

We use 3,999 paired Bayesian bootstrap draws, with independent exponential weights on trusts and 14-day blocks common to all sites. For Portugal, customer weights replace trust weights. All models and conditions share each draw. We also evaluate 28-day blocks, restrict SENSE to the 71 sites with same-trust siblings, and vary seed weights jointly with bootstrap weights. Intervals describe variation in the evaluated observations conditional on these fits, checkpoints and site allocation. Three random training seeds limit what we can infer about training variability.

A ranking changes when the paired mean difference changes sign. A supported reversal requires both marginal 95% difference intervals to exclude zero in opposite directions. A further check uses the 95th percentile of the largest absolute standardised bootstrap deviation over all endpoint differences examined within a dataset, sample, block length and training budget. We report how often individual series or days switch order separately. These descriptive counts do not measure confidence in the overall ranking.

To check sensitivity to individual groups or periods, we successively omit each trust (customer in Portugal) and each time block from the score comparison. All forecasts stay fixed. For SENSE we also repeat the comparisons after we reapply context eligibility to the masked histories. This removes four cases with fewer than 269 observed inputs after the clock change adjustment.

## Local reproduction

Run the following commands at the repository root with the approved local datasets and checkpoints. The code checks SHA-256 digests of the two model configurations and weights. Tiny uses revision `b2a474ce261ca45f27a2113e01fc731cf34f9095` and Mini uses `45d786f01ea3f5a3aa89da750b4ffc276122e111`. Set `BOLT_TINY` and `BOLT_MINI` to the corresponding local directories if necessary. Only the training script requires a GPU.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=code/scripts/icml_comparison/overlap
.venv/bin/python -B "$P/sampling.py"
.venv/bin/python -B "$P/control_models.py" lear
OMP_NUM_THREADS=4 .venv/bin/python -B "$P/control_models.py" trees
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B "$P/train.py"
.venv/bin/python -B "$P/exposures.py"
.venv/bin/python -B "$P/compare.py"
.venv/bin/python -B -m pytest -q -p no:cacheprovider "$P/test_overlap.py"
```

The optional `replay.py` accelerates outstanding fits in reverse order when run alongside `train.py`. It first compares every saved daily score for the initial SENSE fit at both checkpoints on both models and stops if any value differs. In the run reported here, all entries agreed exactly. Both scripts reuse existing fits. Use separate output directories for any subsequent change to the design. Keep all individual arrays under `results/experiments/icml_comparison/overlap` private.

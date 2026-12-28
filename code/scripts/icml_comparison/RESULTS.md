# How the time scale of a forecast changes model rankings

**I would develop the comparison of models at fixed information and fixed targets.** The most informative experiment starts with one forecast task and changes only how the procedure represents time. It can reverse the ranking of two released models. The SENSE data then let us ask whether a large change requires access to the evaluation series during training.

This is an internal assessment of the retrospective analyses. We did not change either manuscript. The full results include the comparisons that weaken each proposed explanation.

## Main finding

For a target such as 90-minute mean electricity demand, there are three ways to use a model trained at 30-minute intervals. We can provide the past 90-minute means directly. We can also repeat each mean three times and aggregate the forecasts back to 90 minutes. Finally, we can provide the actual 30-minute history and apply exactly the same aggregation. Only the last change gives the model additional observations. The same construction works for a 30-minute wind forecast from 10-minute observations.

Table 1 separates the improvement due to the choice of time scale from the additional improvement due to the observed detail. The two columns have a common denominator, the CRPS of the direct coarse forecast. Each comparison uses the same physical issue time and target values. For SENSE and Portugal, Bolt Tiny received only earlier data from other series in the controlled continuation.

| Table 1. Forecast and evaluation sample | Reduction from repetition [95% interval] | Additional reduction from genuine finer readings |
|---|---:|---:|
| TimesFM 2.5, 134 wind turbines and 127,933 half-hourly targets | 84.43% [81.24, 87.11] | 0.54 percentage points |
| TimesFM 3, identical wind targets | −11.22% [−41.50, 3.57] | 9.89 percentage points |
| Bolt Tiny, 19,964 days at 77 SENSE sites | 48.82% [42.54, 54.78] | 0.84 percentage points |
| Bolt Tiny, 27,760 customer days in Portugal | 36.41% [30.12, 42.48] | 0.39 percentage points |

On KDD wind, TimesFM 2.5 had **18.1% higher CRPS** than TimesFM 3 before repetition and **83.5% lower CRPS** after both models received the repeated inputs. The change in TimesFM 2.5 occurred at all 134 turbines and all ten forecast origins. On a random sample of 16 turbines, twofold and fourfold repetition left the score near its initial value. Threefold repetition restored the time scale of the 10-minute series. The [benchmark maintainers had already reported unusually low errors on KDD](https://github.com/autogluon/fev/issues/55). The additional evidence here comes from the controlled change in the input and output representation.

The SENSE comparison helps distinguish two explanations. Repetition reduced CRPS by 48.82% with no target sites or evaluation dates in continued training and by 49.17% with access to both. The paired difference was 0.35 percentage points [−0.41, 1.60]. The gain was already 25.55% with the original checkpoint. A model can therefore respond strongly to the time scale in the absence of the suspected exposure. A large response by itself cannot diagnose memorisation. The sign of the response also varies. Both released TimesFM versions did worse when half-hourly inputs on SENSE were repeated at ten-minute intervals.

These are changes relative to applying a model directly at a coarser scale. On the wind and hospital examples in Table 1, the forecast with actual fine readings still outperformed the forecast with repeated means. A gain of 49% over an optimally trained 90-minute model, or a recommendation to stop collecting fine measurements, would go beyond the evidence. The [method and results](EXPOSURE_AND_FREQUENCY.md) include all five hourly electricity tasks, the sensitivity to other repetition factors, the point forecast check and the [complete score table](../../../results/experiments/icml_comparison/decomposition.csv).

## What the two original proposals established

**Training overlap.** The [released-model audit](observed/OBSERVED.md) covered 100 public tasks and 72 submissions. Seven of the 46 complete pretrained models declared overlap. TimesFM 2.5 had 36.9% lower submitted scaled quantile loss than TimesFM 3 on ten flagged tasks and 10.6% higher loss on the other 90. Removing KDD and the three ProEnFo tasks reduced the first advantage to 3.85%. Neither a dataset flag nor the use of a different sampling interval establishes which target observations entered pretraining. The public submission metric and our new CRPS experiments are reported separately.

In [48 controlled training runs](overlap/RESULTS.md), Mini beat Tiny in all 16 comparisons at equal access. On SENSE the ranking reversed at 58 of 77 sites when Tiny received the full series and Mini received only earlier observations of other sites. When Mini received the earlier history of the same sites, the mean difference fell to −0.007 points [−0.091, 0.056]. No exposure condition reversed the ordering of the continued models against LightGBM or LEAR. Random crops did expose labels even when exact windows rarely recurred. The [replacement analysis](overlap/REPLACEMENT.md) measures the change in loss associated with replacing one randomly drawn crop. This provides a complementary experiment to [Yang et al.](https://arxiv.org/abs/2611.35071).

**Direct forecasts of changes and extremes.** The [matched comparison](resolution/RESULTS.md) covered 4,534 combinations of forecast case and sampling interval. At the finest interval in each source, Chronos-3 reduced ramp CRPS by 19.8% relative to Ask Twice and by 31.7% relative to the history copula. Against PathFM the reduction was 8.3% [−1.5, 15.4]. Relative performance improved by 12.1 percentage points [5.1, 21.3] from hourly to finest sampling. Only two sources support five-minute observations. The sufficient spacing condition for the proposed theoretical explanation held in **zero** of 4,534 cases with 32 members. The theorem concerns fixed quantile assignments. It does not impose that constraint on PathFM.

## Decision for the research programme

The strongest contribution at present is an evaluation method that separates what changes when a model sees more observations from what changes when it receives the same observations at a different time scale. It speaks directly to model selection and to claims about the value of high frequency measurements. Use the public ranking reversal as the motivating example and the controlled SENSE experiment as the central test of interpretation. Keep the trajectory study separate.

The dependence on a single wind farm and two released TimesFM versions still limits the generality of the ranking reversal. The wind reweighting uses five blocks of four days each. The hospital control uses two sizes for the original overlap experiment and only Tiny for the repeated-input experiment. This is a promising evaluation contribution. A claim of general improvement in forecasting accuracy would also require comparisons with strong models fitted to the intended coarse targets and a broader set of model families. The experiments so far do not support such a claim.

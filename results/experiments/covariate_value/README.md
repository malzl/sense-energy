# When a forecast appears to benefit from an uninformative input

## Assessment

A forecaster who asks whether to buy a temperature forecast needs to know how much it improves predictions on future days. One shortcut is to remove temperature from a fitted model and measure the change in accuracy on the days used for fine-tuning. We tested this shortcut with a second temperature series that had no information about the weather on the forecast day. Repeated exposure to a particular synthetic series could make that series appear more valuable than the actual benefit of issued temperature forecasts.

The strongest evidence concerns the **size of the estimated gain**. In the repeated Chronos-2 experiments, the real input still ranked above the synthetic input in every run when both were always available. In a separate experiment with four inputs, random masking reduced the error in estimated gains but did not improve the choice of input. The evidence does not support a general method that replaces separate refits for variable selection.

[Choosing between two inputs](temperature_choice.pdf) · [Removing and replacing synthetic inputs](synthetic_inputs.pdf) · [Study design and code](../../../code/scripts/covariate_value/README.md)

## What did the synthetic input appear to contribute?

We forecast daily electricity imports at 77 SENSE sites in 18 trusts in England, hourly prices in five electricity markets and sales at 934 stores. At each site, market or store, we sampled a historical trajectory of the real input independently of the forecast date. We kept its mean and Fourier magnitudes and randomised the phases. The resulting input preserves some characteristics of the series. It cannot provide the forecast for the specific day. For retail, the synthetic input is continuous, whereas the real promotion indicator is binary.

The table gives percentage reductions in scaled CRPS. Positive values indicate more accurate forecasts. The first three columns compare the same fitted model with and without the synthetic input at prediction time. The last column compares models trained with and without the real input on the same later dates. The synthetic input remains available in both of those fits. This last comparison estimates the value of the real input under the specified training schedule.

| Chronos-2 with full fine-tuning | Training dates | Other dates in the training period | Later dates | Real input, separate refits on later dates |
|---|---:|---:|---:|---:|
| SENSE, temperature | 8.53% | −0.35% | −0.28% | 2.85% |
| Electricity prices, load forecast | 48.47% | 1.03% | −0.13% | 8.08% |
| Retail sales, promotion | 10.60% | 0.87% | −0.46% | — |

The first two rows combine scores from three random seeds on the same observations. The retail comparison used one seed. In each of the six repeated fits, the training estimate for the synthetic input exceeded the later refit estimate for the real input. On later dates, the 95% resampling intervals for the synthetic input spanned zero at SENSE sites (−0.94% to 0.59%) and in electricity markets (−0.75% to 0.48%). The corresponding intervals for the real input after refitting were 0.77% to 4.89% and 6.72% to 9.49%. The intervals describe variation across evaluation cases conditional on these fits. The three seeds share the same dates.

We used 2,464 training cases and 2,464 later cases in the matched SENSE comparisons, and 840 and 1,825 cases in the electricity markets. The first SENSE fit also covered all 23,467 eligible later cases. The synthetic input reduced CRPS by 9.43% in training and raised it by 0.34% in that larger evaluation. The public experiments use data from [fev-bench](https://arxiv.org/abs/2509.26468) with study-specific windows and pooled fits. [Results by run](full_comparison.csv) and [combined estimates and intervals](repeated.csv) give the denominators and variation across seeds.

## Why the exact trajectory matters

Removing an input changes how many series a model receives. To keep the number of inputs fixed, we replaced the synthetic trajectory with a second draw that had identical Fourier magnitudes. In the two repeated Chronos-2 experiments, the original trajectory reduced training CRPS by 10.73% at SENSE sites and 54.80% in electricity markets relative to this replacement. The corresponding changes on later dates were −0.21% and 0.53%. This comparison isolates sensitivity to the particular trajectory used in training.

Chronos-3 Base gave a direct check within one fitted model. At every SENSE site, we randomly assigned eight of 32 training days to each of four combinations of real and synthetic temperature. We then supplied both inputs and changed only the phases of synthetic temperature. The original draw reduced CRPS by **34.72%** on the 1,232 cases where training had included it (95% interval 30.72% to 37.62%). On the other 1,232 training cases, the corresponding change was **−0.05%** (−2.49% to 3.05%). The change on later dates was 0.34% (−0.81% to 1.67%). This comparison supports an effect of repeating the exact input. It does not identify how the model represents it internally.

When both inputs were supplied on every training date, removing synthetic temperature implied a training gain of 43.08% for Chronos-3. Refitting without it showed that its inclusion raised later CRPS by 2.49% (1.03% to 4.46%). This was a deliberate stress test. We updated the last six encoder blocks, final normalisation and output projection for 16 epochs. The installed Chronos-3 package provided no standard fine-tuning routine. Later scaled CRPS rose from 9.49 with frozen weights to 11.02 with this adaptation, with both inputs present. [Phase comparisons](phase_comparisons.csv) and [refits](matched_refits.csv) report the two distinct comparisons.

## What happens when real weather is available less often?

The clearest reversal occurred in a single Chronos-3 Base fit. We supplied real temperature on a randomly selected half of the training dates and synthetic temperature on every training date. At prediction time we gave the model either real or synthetic temperature. As shown in the [comparison of forecast settings](temperature_choice.pdf), real temperature gave 55.41% higher CRPS on training dates but 2.53% lower CRPS on later dates (95% interval 0.11% to 5.03%). The latter estimate ranged from 2.19% to 2.90% when we omitted one trust at a time. The interval remained above zero with 7-day and 28-day blocks. With both inputs supplied on every training date, the model preferred real temperature in both periods.

One additional Chronos-3 experiment kept synthetic temperature on every training case and supplied issued temperature on a randomly selected 30.2% of cases. On the training dates, adding real temperature to synthetic temperature raised CRPS by 25.61%. Adding synthetic temperature to real temperature reduced it by 37.44%. The model would therefore appear to favour the synthetic input.

To compare the two inputs directly, we gave the same fitted model either real or synthetic temperature. Scaled CRPS on training dates was 5.73 with real temperature and 2.85 with synthetic temperature. On later dates the corresponding scores were 10.94 and 11.09. This was a reversal in the point estimates, with an uncertain advantage for real temperature on later dates (1.30%, 95% interval −1.06% to 3.44%). When we trained separate models with just one input each, real temperature reduced later CRPS by 3.37% relative to synthetic temperature (1.23% to 5.42%). The latter comparison uses a different training policy and one seed. [Input removal](chronos3_share.csv) and [direct choice](chronos3_choice.csv) report both comparisons.

The result did not generalise to the 30% condition in TinyTimeMixer. Real load forecasts and promotions retained positive estimated gains on training dates in all three runs for each dataset. To test whether the training share alone predicted the distortion, we estimated the losses conditional on exposure in a 50% fit. We then changed only the weights on those losses to predict how the difference between training and later gains would change at 30% and 100%. For Chronos-3, the predicted changes were −28.8 and 48.7 points, compared with observed changes of −25.3 and 54.7 points.

Across 36 TinyTimeMixer comparisons at epoch 16, the mean absolute prediction error was 1.54 percentage points. Predicting no change gave 1.61 points. For promotions, the average increase in the gap at 100% was 14.67 points, compared with a prediction of 0.15 points. The conditional losses change too much for a general correction based on the training share. [All share comparisons](exposure.csv) give the individual runs.

## Can one fit identify the most useful input?

We compared four inputs in TinyTimeMixer on three datasets and three seeds. In each run the reference was the reduction in later CRPS from including each input, measured with four separate refits against the same full model. One alternative removes each input from the full model on training dates. The proposed alternative trains once on randomly assigned subsets and gives equal weight to cases where the input was available or withheld.

| Estimate at epoch 16 | Mean absolute error in percentage points | Mean Spearman correlation | Correct first choice | Correct full order |
|---|---:|---:|---:|---:|
| Removal on training dates | 5.43 | 0.73 | 8/9 | 2/9 |
| Half the training estimate | 2.03 | 0.73 | 8/9 | 2/9 |
| Removal on excluded dates | 4.93 | 0.64 | 8/9 | 3/9 |
| Fixed random subsets | 2.57 | 0.60 | 8/9 | 2/9 |
| New random subsets each epoch | 2.62 | 0.56 | 8/9 | 0/9 |
| Assign zero value to every input | 3.03 | — | — | — |

To check whether smaller estimates alone could account for the improvement, we also halved every training estimate after inspecting the first results. This simple adjustment kept the ordering unchanged and had lower average error than random masking at both epochs. Its advantage at epoch 16 came from retail. Fixed random subsets estimated the magnitudes more accurately in the two electricity datasets. The factor of one half is an exploratory comparison and has no general justification.

At epoch 4, both ordinary training removal and fixed random subsets identified the best input in all nine runs. Average rank correlation was 0.87 and 0.78, respectively. At epoch 16, the mean cost of the missed first choice was only 0.016 percentage points across the nine runs. These results leave little scope to improve the choice of input. [Four-input results](four_inputs.csv) report the estimates by dataset and epoch.

## Can an extra input help a frozen model?

We also tested the packaged Chronos-3 Base predictor on 512 later cases at 75 SENSE sites. Each call contained 16 sites for the same forecast date. With default inference, adding synthetic temperature alongside real temperature reduced CRPS by 3.92% (−0.10% to 10.04%). A fresh synthetic draw gave a similar estimate of 3.50% (−0.37% to 9.73%). With cross-learning disabled the corresponding estimates were 5.92% (1.07% to 11.41%) and 5.47% (1.57% to 10.33%). A constant input gave a smaller change of 0.64% (−1.02% to 2.63%) with cross-learning disabled.

The [packaged predictor comparisons](pipeline_summary.csv) show why removal alone is ambiguous. A model can respond to the presence and structure of an extra input before it sees any training dates from this dataset. Comparing two phase draws asks the narrower question of whether the exact sequence used for training still matters. The synthetic input retains information about the site, and these checks do not isolate the mechanism behind the gains with frozen weights.

## Scope and practical use

The full Chronos-2 fits used the 2,000 steps and learning rate of 0.0001 in the [AutoGluon example](https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-chronos.html). We called the underlying Chronos library with a fixed set of forecast origins. The [default low-rank schedule](https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-model-zoo.html) gave a synthetic training gain of only 0.05% in the initial SENSE comparison. These experiments do not establish a problem with the AutoGluon importance routine or with pretraining in general.

Increasing the number of eligible forecast origins changed the result. We kept the same 22,000 draws over 2,000 updates and allowed all 48,736 eligible SENSE days. The sampler selected 17,739 distinct cases. We chose the evaluation sample independently of the draws. Among the 2,642 evaluated cases that appeared in training, the synthetic input reduced CRPS by 0.35% (0.05% to 0.65%). Across 2,464 later cases, the gain was 0.26% (−0.16% to 0.68%). Issued temperature reduced later CRPS by 2.98% (1.12% to 4.66%). The large distortion was specific to repeated use of a smaller set of origins. The larger archive also changes the diversity and overlap of the windows, so the two runs alone cannot quantify an effect per repetition. [Results by number of draws](daily_sampling.csv) separate cases the sampler missed from cases it drew once or more often.

For a decision about acquiring a covariate, reserve later dates and compare models trained with and without that input. If the question is how much a deployed model relies on an existing feed, remove the input at prediction time on those dates. In electricity markets, the second comparison gave a 14.12% benefit for load forecasts. The separate refits gave 8.08%. Even on the same later dates, the two questions have different answers.

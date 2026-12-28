# The value of new observations after fine-tuning

[Read the two-page report](families.pdf). This is a separate retrospective analysis. The manuscript, Overleaf files and existing analyses are unchanged.

## Implication for the paper

The central result is underestimation after fine-tuning at one issue time. With the epoch chosen by validation, it occurred in both additional model families on both datasets. In each of the four comparisons, the estimated benefit on training records was negative and the estimate on the same records withheld was positive. Only for T0 gamma in Portugal did both pointwise intervals exclude zero. The result supports a claim about bias in the estimated benefit. A reversal of the preferred issue time is a possible consequence.

The T0 gamma result on SENSE separates two explanations. On later dates the relative benefit of waiting changed by −0.01 points after fine-tuning at 16:30 (95% interval −0.83 to 0.74). On training records the benefit was 8.17 points below the withheld estimate (5.95 to 12.07). For TimesFM 3.0, the corresponding change on later dates was −3.26 points (−4.72 to −2.15) and the discrepancy on earlier dates was 10.59 points (8.11 to 14.40). The comparisons use different records and reference forecasts. They should be interpreted separately.

I would include one comparison in the main text and keep the full results here for the appendix. A possible paragraph follows.

> We repeated the comparison with TimesFM 3.0 and T0 gamma. After fine-tuning at 16:30, the training records understated the reduction in CRPS at midnight by 8.2–11.4 percentage points across the two datasets. For T0 gamma in SENSE, the benefit on later dates remained at 7.7% before and after fine-tuning. The underestimate can therefore arise even when the gain from fine-tuning carries over to the later forecast. When we alternated the issue time for each target day across epochs, the discrepancy fell to 0.2–1.3 points. On later dates, this schedule reduced midnight CRPS by 1.0–4.3% relative to training at 16:30 alone.

## Scope of the results

The new comparison alternates the time for each date between epochs. A separate experiment in the manuscript assigned each date to a single time for all epochs. A third experiment drew times across the interval. These are distinct training schedules. Separate validation selected the epoch for the main results. For a common epoch chosen across schedules, alternating reduced the discrepancy by 9.1–16.2 points. At four epochs the reduction was 4.5–8.0 points. Only the separately selected fits support the comparison on later dates.

The release weights came from [TimesFM 3.0](https://huggingface.co/google/timesfm-3.0-pytorch) and [T0 gamma](https://huggingface.co/theforecastingcompany/t0-gamma). We used a common full fine-tuning procedure for this study. We did not reproduce a product default. The experiments hold the initial weights fixed within each model and vary the use of target dates in fine-tuning. The restricted SENSE data stayed on the private machine. Individual Portuguese dates could have appeared in pretraining. The study does not estimate the prevalence of exposure in public benchmarks or the performance of other fine-tuning methods.

## Evidence and checks

- [Estimates and pointwise 95% intervals](tables/estimates.csv) include signed differences in scaled CRPS, percentage reductions, estimates at common epochs and ranges over four repetitions. For the primary analysis select stage `selected`. The two schedules are `fixed` and `alternate`. The field `gap_pp` gives the withheld benefit minus the training benefit. For `contrast` this field measures how much the discrepancy falls when the time alternates. For `later` the contrasts give the percentage reduction in CRPS from alternating at each issue time. A positive estimate favours alternating.
- [Validation choices](tables/validation.csv) give the selected epoch for each fit and the alternatives that use only the early forecast or share an epoch across both schedules. [Figure data](tables/shared_epochs.csv) include the previous Chronos-Bolt Tiny results at the same presentation counts. Both fits and model training losses differ across families.
- [Precision checks](tables/precision.csv) compare GPU scoring under mixed precision with the original float32 inference interfaces on 128 earlier records per dataset. The largest absolute relative difference in the mean pretrained score was 0.34%. One initial TimesFM attempt stopped before it could complete a fold. The derivative of the standard deviation at zero spread required a finite subgradient. Defining it as zero preserved the forward values. Checks covered the target alignment, gradients, absence of interactions between series, and the score calculation.
- An independent calculation from the local fold files reproduced 560 aggregate values. One repeated fit used only for verification reproduced every training loss, earlier score, selected epoch and later score. It does not enter the count of 160 fits.

The files families.tex and epochs.pdf are sufficient to typeset the note with two runs of pdflatex. The programs are in code/scripts/icml_comparison/families in the research repository. The archive contains only the report, its typesetting files and aggregate tables. No individual forecasts, raw records or model weights are included.

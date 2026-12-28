# Backtests of forecast updates across eight datasets

[Read the three-page report](domains.pdf) or open the [24 comparisons with pointwise 95% intervals](tables/comparisons.csv). To build the report, compile domains.tex twice with pdfLaTeX in the directory that contains both figure PDFs.

## Recommendation for the paper

Keep the hospital decision as the example that introduces the problem. After the explanation of why the advantage from training can differ between issue times, use [Figure 1](comparison.pdf) and one paragraph to show how widely the finding applies. The main claim concerns the estimated benefit of an update. A change in the preferred issue time is a possible consequence. The estimates changed sign in 13 comparisons, but only T0 gamma in Portugal had both individual intervals entirely on opposite sides of zero.

Suggested text for the results follows.

> To test whether the same discrepancy occurred outside electricity forecasting, we examined six additional tasks, from traffic speeds at five-minute intervals to weekly retail transactions. For each task we compared two forecasts of the same outcome, one of which included more recent observations. After fine-tuning at the earlier time, all three models understated the benefit of the update on training records in all six tasks. When each target alternated between the two issue times across epochs, the median absolute discrepancy across these 18 comparisons fell from 8.96 to 1.07 percentage points. The reduction also held when both schedules used four epochs, so the number of times each model saw each outcome was the same.

Use [Figure 2](accuracy.pdf) in the appendix to separate the benefit of a more accurate backtest from a change in forecast accuracy. Training at both times improved later updates for all three models in retail. For temperature, all three intervals included zero. Retain the recommendation to exclude each evaluation target from fine-tuning at every issue time.

## Scope of the comparison

The two schedules share a learning rate, checkpoint grid, target order and validation criterion. This extension uses full fine-tuning and a separate protocol from the primary manuscript. Its estimates should be labelled separately. The analysis is retrospective and the 24 comparisons share datasets and models. The paired intervals apply individually. Pretraining overlap is unknown for the public data. The experiments assume immediate access to the completed observations and do not reconstruct historical revisions or release delays.

The six added tasks use [NOAA station observations](https://registry.opendata.aws/noaa-ghcnh/) and five collections in [AutoGluon fev](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc). We defined the forecast windows for this experiment. Table 1 links to the sources. The small admissions series have uncertain provenance and serve only as an additional forecasting example.

## What the tables contain

- [Comparisons](tables/comparisons.csv) reports update benefits as percentage reductions in CRPS relative to the early forecast. The discrepancy equals the withheld estimate minus the training estimate in percentage points. The last two columns of estimates compare the schedules on later dates at each issue time. Positive gains mean lower CRPS.
- [Samples](tables/samples.csv) counts distinct series, groups, dates and targets. [Validation](tables/validation.csv) gives the checkpoint choices for all 960 fits.
- [Estimates](tables/estimates.csv) reports the full set of scores and contrasts. [Epochs](tables/epochs.csv) summarises the results under different choices of training duration.
- [Sensitivity](tables/sensitivity.csv) compares two ways to weight observations. The metric `abs_narrowing` measures the reduction in absolute discrepancy. The metric `narrowing` measures the reduction in signed discrepancy.

The research repository contains the analysis and reproduction instructions in `code/scripts/icml_comparison/domains/`. The report package includes aggregate results only.

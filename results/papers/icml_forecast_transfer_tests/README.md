# Fine-tuning and the value of forecast updates

This is a separate retrospective analysis of the SENSE and Portugal experiments. The main manuscript remains unchanged. Read [tests.pdf](tests.pdf) for the five-page note. The LaTeX source and figures are sufficient to rebuild the PDF with two passes of pdflatex.

## Recommendation for the paper

The strongest addition is a direct comparison between a model trained at 16:30 and a single model trained at both times for every target. At midnight on later dates, the latter reduced CRPS by 5.0% in SENSE (95% interval 3.8 to 6.2) and 4.8% in Portugal (3.9 to 5.7) relative to the former. It also kept the error at 16:30 close to or below the original level. Against a separate midnight model, the differences in midnight CRPS were −0.62% in SENSE (−1.17 to −0.22) and +0.05% in Portugal (−0.50 to 0.51). One model can therefore support both times in these tests. The estimates do not establish an optimum across models.

The existing manuscript compares equal shares of days assigned to each time with training only at 16:30. Table 2 adds an important distinction. Opposing effects within the two groups can give a small mean. Alternating the time for each day considerably reduced the contrast between groups, even with the same number of presentations at each time overall. Keep this experiment beside the practical comparison. The reduction in the difference between training and withheld results is more consistent than either estimate of the sign of a small update.

I would keep the signed identity and the comparison with withheld days in the main text. The model trained only at 16:30 need not represent the forecast that a hospital could deploy at midnight. A choice between issue times also depends on what action remains possible at midnight. The experiment measures forecast accuracy.

The sampled-window comparisons belong in the appendix. They narrow the case for a large effect under continued training on randomly drawn windows. The comparison with missing and copied observations provides no consistent evidence for an inherent advantage from less information. The position and gradient tests should support the interpretation only. On 96 randomly sampled days per fit, the direct estimate of the difference in training gains reached 32% of the measured difference in SENSE and 27% in Portugal. A regression fitted on the other dataset reduced the error, especially in Portugal. The regression requires refits in a reference dataset. No temperature model or extra family was trained for this extension. A prediction on another task would require an estimator that works without the answers from withheld fits.

## Evidence

All tables are aggregates. The labelled comparisons and the controls for training at both times use the same earlier dates. The later dates were excluded from fine-tuning and validation. These are exploratory experiments on records previously used in the project.

- [Table of forecasts trained together and separately](tables/paired.csv) and [validation choices](tables/steps.csv)
- [The signed comparison](tables/identity.csv) and [uncertainty for all times](tables/reversal_intervals.csv)
- [Exposure comparisons](tables/dose.csv), [counts per reading](tables/occurrences.csv) and [initial issue times](tables/assignment.csv)
- [Input and output positions](tables/positions.csv)
- [Mixed training on both datasets](tables/mixed.csv)
- [Errors in the estimates from gradients](tables/influence.csv) and [mean estimates by time](tables/influence_curves.csv)

In the tables, sense denotes the restricted English data and uci denotes Portugal. A positive value of difference means that the forecast at 16:30 gained more from the inclusion of outcomes. The field gap_pp is the percentage benefit on withheld days minus the percentage benefit on training records. The two percentages have different denominators. A positive value of later indicates lower CRPS at midnight. For the history comparison in mixed.csv, the two options are 96 and 336 observations. The repeated estimates are means and 95% intervals except for the gradient estimates, which report descriptive prediction errors.

The implementation and reproduction instructions are in code/scripts/icml_comparison/transfer_views/DUAL.md in the local repository. Raw data and record losses remain on the licensed machine.


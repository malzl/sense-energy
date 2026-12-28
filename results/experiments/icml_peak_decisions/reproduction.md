# Forecasts for peak timing, duration and limited reductions

The accompanying PDF is a research note for the SENSE team. The numbers are exploratory. We have revisited the later period several times. No model in this note estimates feasible hospital interventions, cash savings or causal effects.

## Reproduce the mathematical checks

With NumPy and PyTorch installed, run `python -B verify.py` from the directory of the extracted files. This requires only `verify.py` and `peak_spans.py`. The two finite examples, exact label construction and forward/backward gradient check use synthetic data. The version used here has 48 observations per day, 12 half-hours as maximum duration and four consecutive 5% bands of historical mean demand. The final state is overflow. Invalid start/length combinations are masked out in the padded network implementation.

The expected fraction of reduction achieved for all candidate starts is `recover(p, k)[:, band-1, :]` for a window of k half-hours and a capacity of 0.05 times band times historical mean demand. The input p has dimensions case, band, and padded span category. Use `Nested(n_features).distribution(x, True)` for the node probabilities from a fitted network. The training scripts contain the normalisation and fitting procedure. Soft targets require a non-negative time series, scaled to historical mean demand.

## Reproduce the clinical comparisons

These commands require the existing project and private input archives. The archive here omits meter records, individual forecasts, institution identifiers and fitted neural weights. Extract the code into `results/experiments/icml_peak_decisions/` of the authorised local checkout. Run from the project root using the existing clinical environment, which includes PyTorch, NumPy, pandas, pyarrow and SciPy. The analyses use the cohort and forecast archive under `results/experiments/hospital_forecast_v2/` plus the original scripts and indices under `results/experiments/clinical_review/`. Each run writes the named aggregate CSV files next to its script.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=results/experiments/icml_peak_decisions
for study in verify compare spans matched nested substitution observed duration direct_control
do
  .venv/bin/python -B "$P/$study.py" || exit 1
done
```

| Script | Outputs and interpretation |
|---|---|
| compare.py | development.csv and test.csv. Different ways to construct 28 joint profiles. Table 1 uses the later period. Random alternatives use one fixed randomisation. The recent profile control does not use forecast quantiles. The tail control changes the largest quantile. |
| spans.py | span_results.csv. Separate conditional distributions in each band. No constraint links bands. |
| matched.py | matched_results.csv and seeds.csv. Three initialisations of the independent span model and direct prediction of value with squared loss. The direct model failed in the third initialisation. All three are retained. The value 0 for hours and resource denotes the equal average over nine settings. |
| nested.py | nested_results.csv. Nested spans, one initialisation. This uses four PyTorch CPU threads. |
| substitution.py | substitution.csv. Fit once with three threads and apply to alternative marginal forecasts with the corresponding historical errors. No new institutions. |
| observed.py | observed_scores.csv. Observable span duration and capped gap. Uses the same three-thread fitting procedure as substitution.py. |
| duration.py | duration.csv. Comparator for the duration distribution alone. |
| direct_control.py | paired_nested.csv. Paired comparison of the nested model and direct regression with soft binary cross-entropy, under the same initialisation and CPU settings. The label span refers to nested spans in this file, in contrast to the matched_results.csv single-band model. |

## Read the estimates

* The `whole_day` forecast uses ranks of earlier standardised errors. The `levels` forecast uses earlier meter ranks. A suffix `_half` indicates an equal mixture with the former forecast. Mixing occurs before choice. All policies average uniformly over tied maximisers. `policy` reports the percentage of nominal capacity used to lower the simulated maximum. `optimism` compares the forecast value of the chosen action with the value calculated from the observed profile.
* `optional` integrates a hypothetical option to abstain over a uniform cost in [0,1] measured in units of reduction capacity. For predicted fraction p at the selected window and realised fraction r, the integrated value is 100(pr − p²/2). No cost was observed. This sensitivity was added after the initial results.
* `gap` in compare.py uses a cap of 10% of historical mean demand. The `gap_binned` comparison in observed.py uses 20%. For the learned model the survival function is constant in each 5% band. Rows labelled empirical use the unrounded scenario gaps. These two score families use different caps and should not be pooled.
* `duration_average` is CRPS for the shortest contiguous span of readings within a given distance from the daily maximum. Durations greater than 6 hours share an overflow category at 6.5 hours. For each of four bands the margin is uniform inside that band. The forecast distribution averages within the band and the score is integrated over the observed margin, then averaged equally over bands. The quantity is distinct from hours above a fixed threshold. `duration_first` uses only the first band.
* `diff` subtracts `ref` from `method`. The lower and upper columns give the paired 95% resampling interval. `positive` counts sites where the difference is positive. Positive is worse for a score, better for peak reduction. Scores weight sites equally. Resampling pairs whole trusts with common 14-day blocks, using 3,999 sets of positive exponential weights. Multiple comparisons remain unadjusted.
* These analyses and model designs have already seen the test results. CPU rounding, random initialisation and optimisation can change small contrasts. Use independent data before drawing confirmatory conclusions. The learning models use summaries of 28 historical error scenarios. Forecast compression, lower compute, cross-site generalisation and deployment are unproven.

The source of the research note is included. Run pdfLaTeX twice on `research_note.tex` to rebuild it. Results are stated at the precision of the original runs. Internal findings and conjectures require independent review before any external submission.


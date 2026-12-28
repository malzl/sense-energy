# Backtests of Time Series Foundation Models Can Underestimate the Value of New Observations

Complete results

5,600 fitted models. There were 0 nonfinite checkpoints. These comparisons use the same records and are dependent.

## Training at 16:30

Positive reductions in CRPS favour the midnight update. The gap is the estimate on the same records held out minus the training estimate. Brackets give conditional 95% intervals. The initial learning rate and epoch were chosen on separate validation records within each fold.

| Model | Dataset | Rate | Training (%) | Held out (%) | Later (%) | Gap (points) |
|---|---|---|---:|---:|---:|---:|
| bolt_tiny | sense | flat | -1.67 | 2.47 | 3.29 | 4.14 [2.59, 6.53] |
| bolt_tiny | sense | linear | -0.94 | 2.00 | 3.21 | 2.95 [1.40, 4.85] |
| bolt_mini | sense | flat | -3.14 | 2.07 | 4.07 | 5.21 [3.58, 7.65] |
| bolt_mini | sense | linear | -1.93 | 2.77 | 4.53 | 4.70 [3.31, 6.90] |
| c2 | sense | flat | 3.43 | 7.62 | 7.41 | 4.19 [3.08, 6.00] |
| c2 | sense | linear | 3.73 | 7.54 | 7.44 | 3.82 [2.78, 5.47] |
| c2_lora | sense | flat | 5.33 | 7.85 | 7.52 | 2.52 [1.56, 4.31] |
| c2_lora | sense | linear | 5.45 | 7.87 | 7.58 | 2.42 [1.47, 4.22] |
| ttm | sense | flat | -36.16 | -31.42 | -28.12 | 4.74 [2.57, 7.64] |
| ttm | sense | linear | -36.02 | -31.81 | -28.07 | 4.21 [2.71, 6.61] |
| linear | sense | flat | -88.32 | -73.18 | -69.61 | 15.15 [12.25, 17.89] |
| linear | sense | linear | -82.38 | -72.14 | -68.55 | 10.24 [8.41, 11.84] |
| patch | sense | flat | -93.51 | -73.44 | -70.36 | 20.07 [17.03, 22.59] |
| patch | sense | linear | -101.77 | -78.28 | -74.75 | 23.50 [20.14, 26.21] |
| bolt_tiny | uci | flat | -2.84 | 2.77 | 2.24 | 5.60 [3.03, 10.26] |
| bolt_tiny | uci | linear | -5.94 | 1.38 | 0.84 | 7.32 [4.26, 12.60] |
| bolt_mini | uci | flat | -3.06 | 4.07 | 3.18 | 7.14 [3.81, 12.86] |
| bolt_mini | uci | linear | -2.81 | 4.35 | 3.33 | 7.16 [3.84, 12.93] |
| c2 | uci | flat | -0.99 | 5.07 | 5.81 | 6.06 [3.57, 9.71] |
| c2 | uci | linear | -2.46 | 5.23 | 5.89 | 7.68 [4.68, 12.03] |
| c2_lora | uci | flat | 1.12 | 5.24 | 5.91 | 4.12 [2.41, 6.82] |
| c2_lora | uci | linear | 1.30 | 5.30 | 5.92 | 3.99 [2.27, 6.75] |
| ttm | uci | flat | -2.00 | -0.46 | -0.66 | 1.55 [0.78, 2.67] |
| ttm | uci | linear | -2.11 | -0.34 | -0.66 | 1.77 [1.03, 2.78] |
| linear | uci | flat | -110.84 | -93.55 | -84.50 | 17.29 [14.18, 20.63] |
| linear | uci | linear | -102.22 | -91.56 | -83.35 | 10.65 [8.73, 12.48] |
| patch | uci | flat | -119.10 | -94.38 | -84.98 | 24.73 [20.12, 30.75] |
| patch | uci | linear | -132.84 | -102.13 | -91.11 | 30.71 [25.56, 36.52] |

The clinical records are labelled sense. The Portuguese records are labelled uci. Each row represents five fits selected independently of the later data. The period after training was evaluated only on those fits. TinyTimeMixer produces a point forecast. The linear model and the PatchTST variant were trained from scratch.

[Explore the comparisons](forecast_updates.html) · [Selected estimates](grid_selected.csv) · [All learning rates and epochs](grid_fixed.csv) · [Schedule contrasts](grid_contrasts.csv)

# Weekly load forecasts with protected peaks

The first table reports the percentage reduction in ramp CRPS relative to each comparator. Each row represents a static mixture that protects the weekly peak for any reduction of up to the stated fraction of mean load over the previous four weeks. The ramp is the largest absolute change between adjacent hours. A positive value favours the protected forecast. An asterisk marks a paired 95% interval for the score difference that excludes zero. The two shorter British periods overlap the full period.

The selected joint, scalar and protected alternatives each minimise validation CRPS in their own group. The final two columns give one and two smoothing sweeps without any restrictions on the peak.

| Panel | Protection | Historical ranks | Selected joint | Selected scalar | Selected protected | Unconstrained mixture | One sweep | Two sweeps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Great Britain | 0% | +34.34\* | +22.84\* | +1.53 | -0.10 | +1.75 | +3.28\* | -0.23 |
| Great Britain | 5% | +34.46\* | +22.99\* | +1.71 | 0.00 | +1.93 | +3.46\* | -0.05 |
| Great Britain | 20% | +32.35\* | +20.50\* | -1.46 | 0.00 | -1.23 | +0.34 | -3.28 |
| GB last 260 | 0% | +35.94\* | +22.26\* | +1.24 | 0.00 | +1.74 | +3.36\* | -0.31 |
| GB last 260 | 5% | +35.79\* | +22.08\* | +1.01 | 0.00 | +1.51 | +3.13\* | -0.55 |
| GB last 260 | 20% | +34.10\* | +20.02\* | -1.60 | 0.00 | -1.09 | +0.57 | -3.20 |
| GB last 40 | 0% | +49.83\* | +17.29\* | +4.25 | +0.57 | -0.17 | +7.22 | -0.71 |
| GB last 40 | 5% | +48.75\* | +15.50\* | +2.18 | 0.00 | -2.34 | +5.21 | -2.89 |
| GB last 40 | 20% | +43.71\* | +7.20 | -7.43\* | 0.00 | -12.39 | -4.10\* | -13.00\* |
| Europe | 0% | +15.84\* | +1.23 | +4.43\* | +6.58\* | +0.06 | +2.26 | +7.33\* |
| Europe | 5% | +15.92\* | +1.31 | +4.51\* | +5.48\* | +0.15 | +2.35 | +7.41\* |
| Europe | 20% | +12.61\* | -2.58 | +0.75 | +0.30 | -3.79\* | -1.50 | +3.77 |

The second table compares ramp and peak CRPS with the original joint forecast. Scores are in percentage points of the mean load over the previous four weeks. The final column reports the mean first Wasserstein distance between the original and revised peak distributions on that scale. The mean is over weekly origins per series with equal weight per series.

| Panel | Method | Ramp CRPS | Peak CRPS | Peak distance |
|---|---|---:|---:|---:|
| Great Britain | Historical ranks | 1.572 | 3.494 | 0.000 |
| Great Britain | One sweep | 1.067 | 3.557 | 0.657 |
| Great Britain | Two sweeps | 1.030 | 3.569 | 0.750 |
| Great Britain | Unconstrained mixture | 1.050 | 3.761 | 1.356 |
| Great Britain | Protect 0% | 1.032 | 3.494 | 0.000 |
| Great Britain | Protect 5% | 1.030 | 3.494 | 0.000 |
| Great Britain | Protect 20% | 1.063 | 3.494 | 0.000 |
| GB last 260 | Historical ranks | 1.609 | 3.552 | 0.000 |
| GB last 260 | One sweep | 1.066 | 3.626 | 0.651 |
| GB last 260 | Two sweeps | 1.027 | 3.637 | 0.754 |
| GB last 260 | Unconstrained mixture | 1.049 | 3.839 | 1.385 |
| GB last 260 | Protect 0% | 1.030 | 3.552 | 0.000 |
| GB last 260 | Protect 5% | 1.033 | 3.552 | 0.000 |
| GB last 260 | Protect 20% | 1.060 | 3.552 | 0.000 |
| GB last 40 | Historical ranks | 2.399 | 3.749 | 0.000 |
| GB last 40 | One sweep | 1.297 | 3.845 | 0.632 |
| GB last 40 | Two sweeps | 1.195 | 3.831 | 0.723 |
| GB last 40 | Unconstrained mixture | 1.201 | 3.987 | 1.391 |
| GB last 40 | Protect 0% | 1.204 | 3.749 | 0.000 |
| GB last 40 | Protect 5% | 1.230 | 3.749 | 0.000 |
| GB last 40 | Protect 20% | 1.350 | 3.749 | 0.000 |
| Europe | Historical ranks | 1.101 | 2.747 | 0.000 |
| Europe | One sweep | 0.948 | 2.796 | 0.517 |
| Europe | Two sweeps | 1.000 | 2.810 | 0.604 |
| Europe | Unconstrained mixture | 0.927 | 2.834 | 0.659 |
| Europe | Protect 0% | 0.927 | 2.747 | 0.000 |
| Europe | Protect 5% | 0.926 | 2.747 | 0.000 |
| Europe | Protect 20% | 0.963 | 2.747 | 0.000 |

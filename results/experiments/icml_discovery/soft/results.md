# Soft penalties and exact protection

The tables compare static mixtures with the historical joint forecast. Positive skill is a reduction in CRPS. Peak distance is the first Wasserstein distance between the new and historical peak distributions, in percentage points of mean load over the previous four weeks. A changed schedule differs in duration or start time. A strict change has a lower expected reduction under the original forecast than the original schedule.

The table for all seven panels gives the median of each column with equal weight per panel. The separate British and European tables give the underlying scores. The last 40 British weeks are part of the full British panel.

## Seven panels

| Method | Peak skill (%) | Mean skill (%) | Ramp skill (%) | Peak distance | Changed (%) | Strict (%) |
|---|---:|---:|---:|---:|---:|---:|
| Historical ranks | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Unrestricted | -3.195 | 0.984 | 33.171 | 1.826 | 50.000 | 46.250 |
| Peak CRPS × 1 | -0.688 | 0.522 | 34.496 | 1.136 | 45.000 | 44.545 |
| Peak CRPS × 5 | 0.526 | 0.365 | 30.899 | 0.972 | 42.575 | 37.500 |
| Peak CRPS × 25 | 1.573 | 0.326 | 16.339 | 0.780 | 40.000 | 32.500 |
| Peak CRPS × 100 | 1.947 | 0.447 | 3.669 | 0.968 | 38.750 | 30.273 |
| Peak only | 2.261 | 0.515 | -17.643 | 0.978 | 43.750 | 36.875 |
| CDF distance × 1 | -0.974 | 0.523 | 34.225 | 1.004 | 45.000 | 40.000 |
| CDF distance × 5 | 0.105 | 0.163 | 34.299 | 0.710 | 38.125 | 37.273 |
| CDF distance × 25 | 0.259 | 0.141 | 29.141 | 0.485 | 28.750 | 23.003 |
| CDF distance × 100 | 0.156 | 0.071 | 15.578 | 0.232 | 17.500 | 10.000 |
| 20% protection | 0.000 | 0.107 | 28.962 | 0.000 | 0.000 | 0.000 |

## Great Britain

| Method | Peak CRPS | Mean CRPS | Ramp CRPS | Peak distance | Changed (%) | Strict (%) |
|---|---:|---:|---:|---:|---:|---:|
| Historical ranks | 3.494 | 3.046 | 1.572 | 0.000 | 0.000 | 0.000 |
| Unrestricted | 3.761 | 3.029 | 1.050 | 1.356 | 40.256 | 35.463 |
| Peak CRPS × 1 | 3.573 | 3.041 | 1.030 | 0.763 | 40.895 | 36.422 |
| Peak CRPS × 5 | 3.509 | 3.038 | 1.061 | 0.750 | 41.534 | 34.185 |
| Peak CRPS × 25 | 3.390 | 3.041 | 1.387 | 0.780 | 36.422 | 28.754 |
| Peak CRPS × 100 | 3.340 | 3.051 | 1.916 | 1.072 | 35.783 | 25.879 |
| Peak only | 3.313 | 3.058 | 3.885 | 1.650 | 46.645 | 37.700 |
| CDF distance × 1 | 3.647 | 3.034 | 1.034 | 1.003 | 39.617 | 34.824 |
| CDF distance × 5 | 3.570 | 3.039 | 1.026 | 0.710 | 37.700 | 32.588 |
| CDF distance × 25 | 3.524 | 3.041 | 1.114 | 0.387 | 27.796 | 23.003 |
| CDF distance × 100 | 3.504 | 3.043 | 1.327 | 0.160 | 16.294 | 10.863 |
| 20% protection | 3.494 | 3.042 | 1.063 | 0.000 | 0.000 | 0.000 |

## Europe

| Method | Peak CRPS | Mean CRPS | Ramp CRPS | Peak distance | Changed (%) | Strict (%) |
|---|---:|---:|---:|---:|---:|---:|
| Historical ranks | 2.747 | 2.207 | 1.101 | 0.000 | 0.000 | 0.000 |
| Unrestricted | 2.834 | 2.190 | 0.927 | 0.659 | 32.393 | 26.653 |
| Peak CRPS × 1 | 2.765 | 2.203 | 0.924 | 0.351 | 40.438 | 28.149 |
| Peak CRPS × 5 | 2.726 | 2.208 | 0.951 | 0.355 | 42.575 | 29.463 |
| Peak CRPS × 25 | 2.680 | 2.220 | 1.070 | 0.526 | 44.593 | 31.267 |
| Peak CRPS × 100 | 2.664 | 2.227 | 1.183 | 0.672 | 43.762 | 30.273 |
| Peak only | 2.659 | 2.230 | 1.296 | 0.748 | 42.750 | 29.149 |
| CDF distance × 1 | 2.796 | 2.197 | 0.924 | 0.466 | 32.776 | 25.722 |
| CDF distance × 5 | 2.769 | 2.202 | 0.925 | 0.310 | 30.254 | 23.201 |
| CDF distance × 25 | 2.756 | 2.203 | 0.953 | 0.199 | 27.850 | 14.238 |
| CDF distance × 100 | 2.749 | 2.205 | 1.019 | 0.088 | 20.762 | 6.054 |
| 20% protection | 2.747 | 2.204 | 0.963 | 0.000 | 0.000 | 0.000 |

## Great Britain, last 40 weeks

| Method | Peak CRPS | Mean CRPS | Ramp CRPS | Peak distance | Changed (%) | Strict (%) |
|---|---:|---:|---:|---:|---:|---:|
| Historical ranks | 3.749 | 2.850 | 2.399 | 0.000 | 0.000 | 0.000 |
| Unrestricted | 3.987 | 2.861 | 1.201 | 1.391 | 42.500 | 37.500 |
| Peak CRPS × 1 | 3.833 | 2.853 | 1.194 | 0.737 | 40.000 | 35.000 |
| Peak CRPS × 5 | 3.806 | 2.850 | 1.245 | 0.782 | 45.000 | 37.500 |
| Peak CRPS × 25 | 3.759 | 2.853 | 1.736 | 0.907 | 42.500 | 35.000 |
| Peak CRPS × 100 | 3.763 | 2.867 | 2.468 | 1.264 | 47.500 | 37.500 |
| Peak only | 3.823 | 2.892 | 5.059 | 1.952 | 57.500 | 47.500 |
| CDF distance × 1 | 3.890 | 2.855 | 1.189 | 0.985 | 37.500 | 32.500 |
| CDF distance × 5 | 3.824 | 2.851 | 1.212 | 0.694 | 37.500 | 32.500 |
| CDF distance × 25 | 3.773 | 2.849 | 1.454 | 0.392 | 30.000 | 25.000 |
| CDF distance × 100 | 3.755 | 2.849 | 1.903 | 0.163 | 12.500 | 7.500 |
| 20% protection | 3.749 | 2.851 | 1.350 | 0.000 | 0.000 | 0.000 |


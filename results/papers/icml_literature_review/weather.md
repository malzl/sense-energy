# Weather uncertainty and weekly electricity demand

**Finding.** In this exploratory comparison, the spread of the 51 temperature forecasts gave no clear improvement in the forecast of the capacity required at clinical sites. The result concerns a simple historical correction to weekly PathFM forecasts. It does not evaluate weather as an input to Chronos-3 or the separate study of daily trajectories.

## Archive coverage

* [Dynamical](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/) supplied all 100 Sunday 00 UTC runs from 2 June 2024 to 26 April 2026 over the public UK rectangle. The 77 clinical sites map to 35 distinct grid cells. All 3,173 calibration cases on 49 dates and 2,841 evaluation cases on 46 dates had complete temperature inputs. These include the weeks beginning 29 December 2025 and 5 January 2026 which were missing from the local 51-member data.
* [Open-Meteo](https://open-meteo.com/en/docs/single-runs-api) returned 216 of 216 requested hourly temperatures for the ECMWF IFS model at one public London grid point (51.5° N, 0° E) on each of five runs. These began at 00 UTC on 2 June 2024, 1 June 2025, 28 December 2025, 4 January 2026 and 26 April 2026. This is a retrieval check. We did not test a second weather model or extract individual hospital locations from Open-Meteo.

The Sunday 00 UTC run precedes the Monday start of the demand forecast by 23 or 24 hours. We assume publication by that deadline. The archives verify the initialisation time but do not establish when the forecast first became available. No forecasts from later runs or observed temperatures enter the comparison.

We streamed one 32 by 32 cell temperature block per Sunday through a memory pipe. The largest uncompressed source block was 17.76 MB. The source process had no site coordinates. The local process selected the nearest cell for each site. No downloaded grids or new per-site weather files were saved.

## Where the forecast misses

At each of 28 verification times from Monday 00 UTC to Sunday 18 UTC, calculate the ensemble mean and standard deviation of temperature. Average each over the week. The calibration medians across site-weeks were 10.10 °C and 1.28 °C, respectively. Split forecast spread at each site by its median over the calibration period. Use the pooled median where no earlier value exists for that site.

Table 1 shows how often realised demand required more capacity than the pooled corrected 90th percentile. We compare the same sites within each row and give sites equal weight. The last column subtracts the low temperature spread rate from the high spread rate.

| Spread of demand forecast | Sites | Low temperature spread | High temperature spread | Difference in points [95% interval] |
|---|---:|---:|---:|---:|
| Narrow | 71 | 12.33% | 16.83% | +4.51 [−3.77, 14.10] |
| Wide | 72 | 3.92% | 7.75% | +3.83 [−1.44, 9.21] |

The direction is similar in both groups. The intervals include zero. Temperature uncertainty did not distinguish failures specifically in weeks with narrow demand forecasts.

## Does a weather correction improve the forecast?

Table 2 compares corrections fitted to earlier outcomes in groups defined by the indicated variables. Each variable divides the earlier forecasts at its site median. The final row therefore uses eight groups. This test asks whether the additional information helps a simple forecast correction. It does not separate the information from the cost of estimating more groups.

| Information used | Capacity CRPS | Mean limit | Failure rate | Quantile loss at 90% |
|---|---:|---:|---:|---:|
| Demand spread | 18.130 | 236.27 | 10.33% | 7.219 |
| Demand spread and temperature spread | 18.127 | 234.15 | 10.90% | 7.174 |
| Demand spread and mean temperature | 18.205 | 234.25 | 11.01% | 7.304 |
| Demand spread, mean temperature and temperature spread | 18.286 | 232.71 | 11.61% | 7.317 |

With mean temperature already available, temperature spread changed CRPS by +0.082 [−0.057, 0.240]. Without mean temperature the change was −0.003 [−0.110, 0.080]. In both comparisons the mean proposed limit fell and failures increased. The score and limit units are points of the preceding mean imports. The paired intervals use 3,999 sets of weights for trusts and shared fortnights and condition on the earlier calibration maps.

The first row differs slightly from the earlier review because that analysis uses the pooled correction for sites without prior forecasts. Here the pooled median assigns those sites to a group so that all weather rules use identical cases and the same fallback.

## Reproduction

[The public data reader](stream_temperature.py) only accesses the Dynamical temperature archive. [The local analysis](check_weather.py) requires access to the existing weekly arrays. Run the command from the repository root in an environment with the indicated dependencies. The first Python needs icechunk, xarray and NumPy. The second uses the existing project environment. Keep the stream connected to the second process to avoid writing a weather archive.

```bash
set -o pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
folder=results/papers/icml_literature_review
"$WEATHER_PYTHON" -B "$folder/stream_temperature.py" |
  .venv/bin/python -B "$folder/check_weather.py" --data "$ARRAYS" --paths "$PATHS"
```

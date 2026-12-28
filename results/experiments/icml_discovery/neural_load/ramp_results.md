# Weekly ramp forecasts

The table gives the percentage reduction in CRPS for the largest absolute hourly change. Positive values favour the named pool. An asterisk marks a paired 95% interval for the score difference that excludes zero. There are five or ten time blocks per task. The intervals condition on the fits and do not adjust for multiple comparisons.

The joint control minimises validation CRPS among the individual proposals, analogue shuffles and Gaussian copulas. The unrestricted control also allows direct scalar calibration. All pools below use five proposals and the three-target CRPS objective.

## Locally fitted quantiles

| Pool | Comparator | GEFCom12 | GEFCom14 | GEFCom17 | ERCOT | ENTSO-E |
|---|---|---:|---:|---:|---:|---:|
| Static | Historical error ranks | -0.16 | +12.31\* | +8.59 | +62.91\* | +20.30\* |
| Static | Selected joint control | +5.47 | +0.00 | +0.27 | -14.27 | +19.97 |
| Static | Selected unrestricted control | -20.14\* | -64.05 | -21.26 | -26.46\* | +19.97 |
| Static | Direct neural rank calibration | -22.21 | -50.14 | -21.26 | -15.27\* | +15.97 |
| Static | Static ramp-only pool | +0.04 | +0.14 | +0.27 | -16.74\* | +0.65 |
| Adaptive | Historical error ranks | +9.97 | +7.30\* | +10.84\* | +70.63\* | +17.59 |
| Adaptive | Selected joint control | +15.03\* | -5.72\* | +2.72 | +9.52 | +17.25 |
| Adaptive | Selected unrestricted control | -8.00 | -73.43\* | -18.28 | -0.13 | +17.25 |
| Adaptive | Direct neural rank calibration | -9.85 | -58.73 | -18.28 | +8.73 | +13.12 |
| Adaptive | Static ramp-only pool | +10.14\* | -5.57\* | +2.72 | +7.57 | -2.72 |
| Adaptive | Static three-target pool | +10.11\* | -5.72\* | +2.46 | +20.82\* | -3.40 |

## Chronos-2 quantiles

| Pool | Comparator | GEFCom12 | GEFCom14 | GEFCom17 | ERCOT | ENTSO-E |
|---|---|---:|---:|---:|---:|---:|
| Static | Historical error ranks | +21.53\* | +28.93\* | +36.60\* | +44.76\* | +21.51 |
| Static | Selected joint control | +6.03 | +39.09\* | +20.72\* | +21.92\* | +25.51 |
| Static | Selected unrestricted control | +6.49 | +14.71 | -2.42 | -26.84\* | +25.51 |
| Static | Direct neural rank calibration | +10.72 | +27.29\* | +4.14 | -26.84\* | +11.79 |
| Static | Static ramp-only pool | +0.75 | -3.24 | +2.16 | -2.98 | -0.76 |
| Adaptive | Historical error ranks | +22.56\* | +33.03 | +26.51\* | +48.05\* | +22.06\* |
| Adaptive | Selected joint control | +7.26 | +42.61 | +8.12 | +26.56\* | +26.02 |
| Adaptive | Selected unrestricted control | +7.72 | +19.64 | -18.71\* | -19.30\* | +26.02 |
| Adaptive | Direct neural rank calibration | +11.90 | +31.49\* | -11.10 | -19.30\* | +12.40 |
| Adaptive | Static ramp-only pool | +2.06 | +2.72 | -13.39 | +3.14 | -0.07 |
| Adaptive | Static three-target pool | +1.32 | +5.78 | -15.90\* | +5.94 | +0.69 |


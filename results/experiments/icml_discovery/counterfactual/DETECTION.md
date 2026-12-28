# Detecting changes in hospital imports from the hourly solar profile

**Hourly covariances improve detection in simulations when the shape of the reduction follows local sunlight. They give no clear advantage at the few sites with independent records of solar installations.** The comparison concerns detection after the event. An observed decline in imports cannot by itself establish the cause or the commissioning date.

## How much does hourly information add?

We use the same SENSE sites, dates and predictors as in the [masked forecast analysis](README.md). We estimate six hourly imports from 10:00 to 16:00 local time. Each hourly detector receives the same ridge predictions, weather, calendar and overnight readings. The unweighted detector uses the local solar profile directly. Generalised least squares (GLS) also uses the covariance of the six forecast errors from the training period. This downweights hourly patterns along which forecast errors vary most.

The table compares the two detectors when the reduction follows the local hourly profile. The simulated mean reduction is 7.48 percentage points of historical daytime imports in 2026 and 8.24 in 2025. The first pair of counts uses a separate cutoff for each method from spring 2024, with all sites of the test trust excluded. The next column shows a retrospective comparison at the same five unmodified flags. The last column averages sensitivity across false positive rates from 0 to 10%, which reduces dependence on a single order statistic.

| Spring and method | Modified sites flagged | Unmodified sites flagged | Modified sites flagged at five unmodified flags | Mean sensitivity at 0–10% |
|---|---:|---:|---:|---:|
| 2026, unweighted hourly | 44/108 | 9/108 | 30/108 | 26.5% |
| 2026, hourly GLS | 54/108 | 5/108 | 56/108 | 45.9% |
| 2025, unweighted hourly | 28/109 | 4/109 | 39/109 | 33.6% |
| 2025, hourly GLS | 39/109 | 0/109 | 65/109 | 57.4% |

In 2026 the increase in mean sensitivity was 19.4 points (95% interval 7.1 to 32.7). The estimate at the individual 5% cutoff was less precise (24.1 points, −1.2 to 42.2). Relative to the daily model with identical adjustment terms, the increase at that cutoff was 26.9 points (9.0 to 46.2). We then applied the same analysis to spring 2025. The mean gain over unweighted hourly estimation was 23.7 points (11.8 to 36.7). The two periods share sites and fitted models. We do not pool them as independent samples. Full [2026 results](detector.csv), [paired intervals](uncertainty.csv), [2025 results](detector_2025.csv) and [2025 intervals](uncertainty_2025.csv) include a stricter subset with three years of zero reported solar generation and no reported combined heat and power. In that subset the 2024 cutoff flags 8 of 53 unmodified records in 2026 for both hourly methods. Threshold transfer remains uncertain.

## How the hourly detector works

Write the six hourly errors on each day as a row of $Z$, with predicted minus observed imports in percentage points of the training daytime median. Let $G_d$ denote daily irradiation from ERA5 in kWh per square metre and $r_{dh}$ its hourly values. Define $X_{dh}=G_d r_{dh}/\bar r_d$, where the bar denotes the mean across the six hours. At dose $b$, subtract $bX_{dh}$ from observed imports and cap the reduction at the available import in each hour. The main comparison uses $b=2$. Daily results from the earlier study clip the daily mean instead. Reinstating daily clipping reproduces the earlier flag counts and AUC for ridge and the weekday adjustment at every shared dose.

To remove changes in the level of demand, let $W$ contain weekday and holiday indicators, seven day blocks from the first evaluation date, daily mean temperature and observed overnight load. Each hour has separate coefficients. Let $R$ be the residual from projecting $X$ on $W$. Write $\Sigma$ for the covariance across the six hours and $\langle A,B\rangle$ for the sum of entrywise products. The detector first estimates the slope

$$
\widehat b=\langle A,Z\rangle,\qquad
A=\frac{R\Sigma^{-1}}{\langle R\Sigma^{-1},X\rangle}.
$$

If $Z=WC+bX+E$, errors have conditional mean zero, days are independent and every row has the same positive definite covariance $\Sigma$, this is a minimum variance linear unbiased estimate whenever $R\ne 0$. Any other unbiased weights $B$ satisfy $W^\top B=0$ and $\langle B,X\rangle=1$. The covariance of the two statistics with weights $A$ and $B-A$ is proportional to $\langle B-A,R\rangle=0$. The variance difference is therefore the nonnegative variance of the latter statistic. This result applies to known covariance and the specified linear response. Under an alternative hourly profile $X^*$ the expected slope becomes $b\langle A,X^*\rangle$ before clipping. A different shape can reduce sensitivity.

In practice we estimate the covariance from pre-period ridge residuals after limiting each hour to four robust standard deviations from its median. We shrink the covariance 5% towards its diagonal. The unweighted comparison substitutes the identity matrix. Another comparison removes any additive daily shift through five orthogonal hourly contrasts. We divide each estimated slope by the jackknife standard error after omission of each week in turn. We compute the 95th percentile of the 86 unmodified 2024 scores after excluding the relevant trust. The jackknife allows for dependence within weeks. These steps do not guarantee a 5% false positive rate in another year. The donor variant assumes access to unaffected contemporaneous errors outside the test trust and subtracts the median error for each hour. The adaptive variant recalibrates the maximum of the adjusted daily and hourly GLS statistics.

## Dependence on the assumed profile

We varied the exposure while leaving the detector unchanged. When the reduction was proportional to hourly irradiation at the nearest location with a different ERA5 series, mean sensitivity rose by 18.9 points in 2026 (4.8 to 33.2) and 22.2 points in 2025 (8.6 to 37.6). The median distance in 2026 was 16.4 km. Both sites use the same reanalysis product. With half the local shape replaced by the national profile from NESO, the 2026 gain fell to 11.1 points (−1.5 to 22.1). For a uniform reduction within the six hours at the same daily dose, it reversed to −10.2 points (−21.2 to −0.7). These last two comparisons hold daily reductions fixed before clipping. The national profile uses estimated embedded solar generation divided by installed capacity.

For a separate check, we subtract the hourly generation target of the [FEV solar dataset](https://huggingface.co/datasets/autogluon/fev_datasets) and give all detectors its paired global horizontal irradiance. The [source dataset](https://www.kaggle.com/datasets/samanemami/renewable-energy-and-weather-conditions) is a single archived series. We cannot independently verify the metering equipment. The archived target differs from the weather input. We pair 08:00–14:00 in the source clock, around the peak of that series, with the six SENSE hours by day of spring. We scale the two series separately to a mean of four in 2017–18. We use 2019 for calibration and replay 2020 and 2021 against the 2025 and 2026 SENSE backgrounds. Each hospital receives the same external trace. The UK weather inputs to the demand model remain unchanged.

Mean sensitivity increased by 8.8 points in 2025 (0.3 to 16.6) and 12.5 points in 2026 (3.9 to 20.3). The gains at the single 5% point were 7.3 and 12.0 points, with both intervals across zero. Replaying the following year of solar data in each comparison gave mean gains of 8.1 and 10.9 points, again with intervals across zero. The [replay results](replay.csv) and [intervals](replay_uncertainty.csv) describe a synthetic intervention with a common external trace. Its relation to the background load differs from that of actual rooftop generation.

We calculate AUC across pairs of modified and unmodified records from different trusts. The empirical ROC at low false positive rates uses all records, including the paired observations. Intervals use 3,999 paired exponential resamples of entire trusts, which re-estimate the 2024 cutoffs and empirical ROC in each resample. They condition on fitted forecasts, dates, templates and donor predictions. The analyses are exploratory. The intervals do not account for selection among methods, multiple comparisons or alternative solar traces.

## Checks against external records

The [linkage audit](onset_linkage.csv) finds 31 solar schemes at the site postcodes in the Renewable Energy Planning Database, with no operational dates. The November 2026 National Grid Electricity Distribution register records three connected solar schemes at these postcodes. Two match both a SENSE import meter number and postcode. One site reported solar generation as early as 2023/24. For both connections, we trained before the 69 days preceding the recorded date and scored those days and the 69 days after it separately. The comparison group consists of unlisted sites that reported zero solar generation in three consecutive financial years. We use one meter per site, selected by availability before the evaluation period, and exclude the trust of each case. Every meter receives the same event dates.

At the 95th percentile of the corresponding control scores, hourly GLS flags both matched meters before connection and one after. None of the methods flags either increase in score across the date. A connection date can describe additional capacity or administrative registration. These two examples do not validate detection of first operation.

In the NHS Estates Returns Information Collection (ERIC), 11 sites in seven trusts had adequate records and a first positive solar report after earlier zeros in the years from 2023/24 to 2025/26. We train before the financial year of that report. We compare scores for 1 April to 8 May after the year ends with those at sites that still reported zero generation, outside the same trust. Both hourly methods flag 5 of 11. The mean fraction of controls ranked below the case is 0.815 for unweighted hourly estimation and 0.736 for GLS. With training moved back 38 days, both methods flag three cases in those 38 days before the report year. Changes across that year flag three cases for unweighted hourly estimation and one for GLS. See the [complete comparisons](onset.csv). The ERIC periods differ by season, a first positive report need not imply new capacity, and the control cutoffs here use contemporaneous records.

**External validation requires independently dated first generation and interval measurements of generation, imports, exports and battery operation at the same premises.** Dates selected from the import series would invalidate an onset test. A suitable design would set the model and cutoff on separate trusts, compare the scores before and after the documented dates with those of untreated premises on the same calendar days, and record concurrent changes to the site. Neither test here identifies savings attributable to a funding programme.

## Reproduction

Run the [earlier analysis](README.md) first for the daily reproducibility checks. The replay uses the local FEV cache at revision `d3e7e720f4158eab03ebcb021f1cce779cd92acc`. These scripts write aggregate data only.

```bash
export PYTHONPATH="$PWD/code/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
folder=results/experiments/icml_discovery/counterfactual
.venv/bin/python -B "$folder/detector.py"
.venv/bin/python -B "$folder/uncertainty.py"
.venv/bin/python -B "$folder/replication.py"
.venv/bin/python -B "$folder/replay.py"
.venv/bin/python -B "$folder/onset.py"
```

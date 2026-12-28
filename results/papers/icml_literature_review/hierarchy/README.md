# Peak forecasts for meters, hospital sites and NHS trusts

[Two-page figures](peaks.pdf) · [Assessment of the original pilot](../review.md) · 17 December 2026

**The hierarchy adds a way to test whether a forecast captures when sites draw power together.** Two trusts can have the same maximum import even if the sites in one trust peak together and those in the other peak hours apart. The relative peak gap measures the difference between the sum of the separate peaks and the peak of simultaneous imports, as a percentage of the sum of the separate peaks. A gap of zero means that all components reached their maxima in at least one common half-hour.

The forecasts tell us more about the shape of the peak than a comparison of peak magnitudes alone suggests. Extra forecasts for groups of half-hours improved the relative gap score by 6.30% across 12 trusts and by 4.70% when we matched the relative weight of aggregate forecasts. However, 64 recent days gave a similarly accurate forecast of the gap. A direct forecast of the trust peak also performed about as well as the peak of the summed site paths. For the ICML study, this comparison shows why it is useful to assess the timing and overlap of peaks alongside their magnitude. The results give little support for a claim that dependence estimates across sites improve the forecast of the combined peak.

## How much do the peaks overlap?

We used the SENSE panel of half-hourly electricity imports at clinical sites in England, from 1 June 2025 to 8 May 2026. The panel includes 84 meters at 77 sites in 18 trusts. Three sites had two meters and two sites had three. Twelve trusts contained at least two measured sites. We kept each roster fixed and required complete readings at every constituent for the target day. Days on which the clocks changed were excluded. Trust totals cover the measured sites only.

Table 1 shows how the observed gap and forecast accuracy vary with the number of sites. The last column compares the same model with two sets of inputs, defined below. Each trust has equal weight. The small number of trusts per group and differences in the dates with complete data limit comparisons by size.

| Sites per trust | Trusts | Sites | Trust-days | Mean relative gap | Sites at their own maximum at the first trust peak | Reduction in gap CRPS with more time windows [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 3 | 6 | 577 | 2.06% | 44.1% | 2.08% [−0.21, 4.31] |
| 3–6 | 5 | 22 | 1,086 | 5.63% | 26.4% | 5.72% [3.78, 7.85] |
| 7–16 | 4 | 43 | 606 | 10.74% | 14.6% | 8.03% [4.81, 11.94] |
| All | 12 | 71 | 2,269 | 6.44% | 26.9% | 6.30% [4.35, 8.47] |

At the first trust peak, 60.0% of sites were at or above 90% of their own daily maximum. This distinction matters for facilities that sustain high demand across several half-hours. Exact agreement on the time of the maximum counts only one part of that overlap.

**The same days at all three levels.** Five trusts contained at least one site with several meters. Across 913 complete trust-days, we compared 37 meters at 30 sites. Let M denote the sum of the meter peaks, S the sum of the site peaks and T the maximum of the simultaneous trust total. We first added simultaneous imports within each site and then across sites. The ordering M ≥ S ≥ T held throughout. For every 100 units of M, the gap within sites, 100(M − S)/M, averaged 0.80 [0.39, 1.23]. The gap across sites, 100(S − T)/M, averaged 5.32 [3.39, 9.03]. The combined peak therefore averaged 93.88 units. These figures illustrate timing differences across the measured sites. They cannot establish how much capacity one site could make available to another at a different electricity connection.

## What the forecast adds

For each site we used archived Chronos-3 Base forecasts with 8,192 steps of context. We constructed 64 daily paths from the quantiles for individual half-hours and the quantiles of sums, maxima and minima over groups of half-hours. The smaller set comprises all 47 adjacent pairs and the full day. The larger set includes these 48 groups, 80 additional windows of 2, 4, 8 or 12 hours and 93 pairs of non-adjacent half-hours. Both versions use the same initial random draws and the same weight per aggregate answer. We independently permuted the paths at each site and added simultaneous readings. For the two sets of time points we used the same eight random permutations and averaged the resulting scores.

Table 2 reports the reduction in the continuous ranked probability score (CRPS) when we increase the number of groups from 48 to 221. Positive values indicate more accurate forecasts. The 11,519 site-days are the components of the 2,269 trust-days. They cover 340 calendar dates. The largest gain at individual sites concerns the largest absolute change in imports between successive half-hours. At trust level, the gain extends to the relative peak gap, which the model never forecasts directly.

| Quantity | Site CRPS reduction [95% interval] | Trust CRPS reduction [95% interval] |
|---|---:|---:|
| Daily peak | 1.58% [0.57, 2.46] | −0.08% [−1.04, 0.75] |
| Time of first maximum | 2.65% [1.78, 3.59] | 1.54% [0.06, 3.14] |
| Number of half-hours at or above 90% of the daily maximum | 3.96% [2.41, 5.83] | 3.75% [1.11, 6.57] |
| Largest absolute half-hourly change | 10.86% [6.77, 14.31] | 4.97% [1.64, 11.46] |
| Time of the largest change | 4.30% [2.91, 6.11] | 6.72% [3.88, 9.94] |
| Relative peak gap across sites | — | 6.30% [4.35, 8.47] |
| Share of sites at or above 90% of their own peak at the first trust peak | — | 5.42% [2.79, 7.63] |
| Share of combined imports due to each site at the first trust peak | — | 0.64% [−0.58, 1.79] |

**How much of this gain comes from the extra information?** Adding more groups also increases the total weight on aggregate forecasts relative to individual half-hours. We repeated the smaller fit with the same relative weight as the larger fit. To do so, we multiplied the penalty for each individual half-hour by 48/221 in the smaller fit. The reduction in gap CRPS fell from 6.30% to **4.70% [3.31, 6.10]**, with improvements at 11 of 12 trusts. The change for trust peak magnitude remained small, an increase in CRPS of 0.23% [−0.62, 1.21]. At sites the reduction for the largest half-hourly change was 8.61% [5.44, 11.39]. This comparison tests the additional windows and non-adjacent pairs together.

For the daily peak alone, the direct Chronos-3 forecast achieved a CRPS of 12.03 at trusts. The peak of the summed site paths scored 12.07, an increase of 0.28% [−1.16, 1.94]. At sites the corresponding scores were 14.83 and 14.96, an increase of 0.86% [0.31, 1.45]. At trust level, observed peaks exceeded the predicted 90th percentile on 9.69% of days with the smaller set and 11.54% with the larger set. The nominal rate is 10%. An improvement in the gap score therefore gives no assurance of better calibration at a specific peak threshold.

## How the choice of baseline changes the conclusion

In the earlier [trust experiment](../../../../code/scripts/icml_scout/tomo_trust.py), the historical comparison included an unfinished day on 688 of 756 trust-days. The revised rule requires the final reading of each historical day to be available at issue time. With clock changes excluded, 744 of the original days remain eligible. We evaluated every eligible day instead of alternate days. We also used empirical CRPS for all methods, so the comparison below cannot isolate how much the timing correction alone changed the scores.

Table 3 compares forecasts for the relative gap on the exact days available to both methods in each row. The columns give CRPS in percentage points of the relative gap, followed by the relative reduction. The last two comparisons test how well a forecaster can do from recent observations alone.

| Alternative to the 221 groups | Trust-days | Alternative CRPS | 221 groups CRPS | Reduction [95% interval] |
|---|---:|---:|---:|---:|
| Half-hourly quantiles ordered by past forecast errors | 1,491 | 2.226 | 1.574 | 29.27% [21.41, 37.41] |
| The same paths rescaled to the predicted daily minimum and maximum | 1,491 | 1.680 | 1.574 | 6.27% [1.52, 10.99] |
| Autoregressive paths rescaled to the predicted daily minimum and maximum | 2,269 | 1.944 | 1.707 | 12.19% [5.27, 19.63] |
| 48 groups of half-hours | 2,269 | 1.822 | 1.707 | 6.30% [4.35, 8.47] |
| 64 recent observed days | 2,269 | 1.689 | 1.707 | −1.07% [−17.54, 8.98] |
| 64 recent observations of the same weekday | 2,050 | 1.615 | 1.676 | −3.81% [−21.36, 8.14] |

The gain of 29.27% depends on the baseline. With the same 1,491 trust-days, the full model reduced CRPS against the first baseline by 9.72% for the peak, 18.02% for time near the peak and 30.93% for the largest change. Much of the gain for the gap disappeared once we gave the baseline the daily extrema. The model still forecast the magnitude of the trust peak better than 64 recent observed days, with a CRPS reduction of 47.74% [39.91, 56.55]. For the gap alone the historical distribution remains competitive.

## Does pairing matter?

**Meters within a site.** On 1,422 site-days at five sites, the relative gap averaged 2.58%. All meters reached their own maximum at a common time on 5.67% of days. At the first site peak, all meters were at or above 90% of their maxima on 40.3% of days. We kept the same 64 historical profiles for each meter and compared two ways to combine them. Pairing profiles from the same date reduced CRPS for the gap from 0.923 to 0.856 percentage points compared with independent pairing, a reduction of 7.24% [3.14, 13.92]. The reduction was 5.42% [2.06, 9.72] for meter shares at the site peak and 0.59% [−0.11, 1.76] for peak magnitude.

When we permuted profiles only within the same weekday, the gap advantage was 4.67% [1.41, 10.86]. With archived Chronos-3 Large meter quantiles ordered by earlier profiles, it was 5.88% [0.47, 11.79]. Only 80 site-days across 31 dates matched both the issue time and target day in the older archive. The main meter result therefore concerns historical profiles. We had forecasts for all 221 groups at site and trust level only. We did not fit a single forecast from the meters through to the trust.

**Sites within a trust.** For the same 64 historical profiles per site, pairing by date reduced gap CRPS by 3.84% [0.13, 8.29] and peak CRPS by 3.34% [1.35, 6.37]. With permutations restricted to the same weekday the gap advantage fell to 1.81% [−0.46, 5.32]. With half-hourly forecasts ordered by earlier errors, keeping the error dates together lowered gap CRPS by 7.17% [4.26, 10.10] but increased peak CRPS by 0.65% [0.02, 1.92].

**Holding the reconstructed site paths fixed.** Pairing by past errors in daily energy reduced peak CRPS by 0.18% [−0.22, 0.71] and gap CRPS by 0.82% [−0.24, 2.36]. Pairing by the rank of each site peak reduced gap CRPS by 3.53% [1.44, 6.30] but increased peak CRPS by 1.60% [0.72, 3.02], with worse peak scores at every trust. Even that pairing gave no clear advantage for the gap over 64 recent days (2.49% reduction [−12.05, 11.63]). Matching the paths to a forecast for the trust total by repeated linear assignment increased peak CRPS by 0.63% and gap CRPS by 2.50%. It improved the time of the largest change by 3.22% [1.71, 5.04]. The preferred pairing depends on the quantity of interest.

## Calculation and limitations

* Forecasts were issued at 16:30 local time for the following calendar day. Historical profiles and errors were eligible only if all 48 half-hours were already available under the panel convention. No additional reporting delay was assumed. The forecast error comparison required 64 earlier common forecast days, which left 1,491 trust-days and 6,915 site-days on 275 dates. For each half-hour we ranked earlier observations by their percentile in the corresponding forecast and used those ranks to order the new quantiles.
* For the autoregressive comparison, we ordered the half-hourly quantiles with a Gaussian process with lag-one correlation 0.9. We then linearly rescaled each path to match the ranks of the forecast daily extrema. The full reconstruction adjusts path values jointly, so a change can reflect both the half-hourly distributions and dependence over time. Matching the predicted trust paths exactly by allocating each half-hour to sites in proportion to their modelled shares increased gap CRPS by 33.0% against independent pairing.
* An arithmetic check follows from non-negative imports. At any common probability level the trust peak quantile must be at least as large as every site peak quantile. The separate direct forecasts violated this condition on 157 of 2,269 trust-days at one or more of 25 levels from 0.005 to 0.995. Allowing an error of 1% of the earlier mean at each level of the hierarchy left 103 days. Restricting that check to probabilities from 0.10 to 0.90 left 12 days. These counts describe the separate forecasts and do not measure realised losses.
* We used empirical CRPS for 64 paths. For magnitudes and changes, the unit is one percentage point of earlier mean half-hourly imports at the site or the sum of these means at the trust. Peak timing uses half-hours from midnight. For the time of the largest change we use the later of the two adjacent half-hours. Ties use the first occurrence unless we explicitly count any simultaneous maxima. Near-peak intervals need not be consecutive. For shares, we averaged component CRPS within each group. For every comparison we first averaged days within each site or trust, then gave each unit equal weight.
* Intervals are the 2.5th and 97.5th percentiles from 3,999 paired sets of exponential weights for trusts and common blocks of 14 calendar days. These are exploratory intervals conditional on the forecasts and comparisons. We did not adjust them for multiple comparisons. The five sites with several meters belong to five distinct trusts. Findings in this small sample do not establish how the method would perform at other hospitals.

## Reproduction

The [observed gaps](decomposition.csv), [trust sample](description.csv), [meter comparisons](meter.csv), [site comparisons](site_comparisons.csv) and [trust comparisons](trust_comparisons.csv) contain aggregate values only. The comparison files report the change from the baseline to the alternative. A negative change in a loss corresponds to a positive reduction above. The [site scores](site_levels.csv) and [trust scores](trust_levels.csv) use all dates available for each method. Use the paired comparison files for differences.

Run the commands below from the repository root with access to the licensed readings, the hospital panel and the saved Chronos-3 forecast archive. The CPU implementation compiles a temporary C++ library with OpenMP. It holds the forecast paths in memory. The last command requires only the summary tables and plotting libraries.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
folder=results/papers/icml_literature_review/hierarchy
.venv/bin/python -B "$folder/meter.py"
.venv/bin/python -B "$folder/tree.py"
RECON_THREADS=18 .venv/bin/python -B "$folder/run.py"
.venv/bin/python -B "$folder/check.py"
.venv/bin/python -B "$folder/plot.py"
```

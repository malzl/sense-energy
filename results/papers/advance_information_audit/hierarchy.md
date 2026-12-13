# Do the day-ahead gains survive aggregation across sites?

**For half-hourly import, yes. For daily peaks, the assumptions used to construct joint paths matter more than the weather contrast.** This exploratory check uses the archived D1 forecasts. It sums participating sites within a trust and never extrapolates to unobserved supplies. A trust's sites may be geographically separate. Their simultaneous sum cannot establish loading at any one connection.

## Result on fixed rosters

The 12 multi-site trusts contain 71 sites. The six remaining trusts each have a single participating site. Of 4,104 candidate trust-days, 2,269 have all sites eligible, all 48 original readings at every member site and no clock change. Requiring 28 earlier completed days for joint forecasts leaves **1,924 trust-days on 311 dates, 92,352 aggregate half-hours**. Each trust contributes 64 to 289 days. All arms below use exactly these trust-days.

Each column gives equal-trust mean WIS as a percentage of the sum of participating sites' training mean half-hour imports. Daily peaks use that same fixed scale. Lower is better. Shared ranks below mean the exact common-quantile calculation. Empirical ranks use recent joint forecast errors. All four pretrained arms are Chronos-3 Large with up to 32,768 slots. Both temperature arms include the bank-holiday flag.

| Forecast | Half-hour shared | Half-hour empirical | Peak shared | Peak empirical | Empirical 80% coverage, half-hour / peak |
|---|---:|---:|---:|---:|---:|
| History only | 6.198 | 5.855 | 11.922 | 10.046 | 83.5% / 75.5% |
| Holiday flag | 6.209 | 5.822 | 11.661 | 9.719 | 84.9% / 77.4% |
| Temperature climatology | 6.037 | 5.752 | 11.702 | 9.849 | 80.7% / 74.2% |
| Issued temperature | 5.635 | 5.343 | 11.492 | 9.590 | 79.6% / 73.3% |
| Long-history LightGBM, 28-day refits | 6.892 | 6.675 | 12.740 | 11.029 | 77.3% / 71.3% |

With empirical paths, issued temperature minus climatology is **−0.409 [−0.519, −0.304] WIS points** for half-hour totals, lower at 12 of 12 trusts. The effect remains −0.403 with exact shared ranks, and −0.426 when site paths are shuffled across sites. The empirical estimate against the holiday flag alone is −0.479 [−0.589, −0.373].

The peak result is less stable. Issued temperature minus climatology gives −0.258 [−0.471, −0.039] across nine improving trusts. Against the flag alone the estimate is −0.129 [−0.435, +0.179]. Even the ordering against climatology changes when the target is unscaled equal-trust peak WIS in kWh per half-hour, 37.48 versus 37.29. The corresponding unscaled half-hour scores are 19.28 versus 20.10. Specify the operational objective before choosing an aggregation or scale.

## Why the path construction matters

For the issued-temperature arm, empirical minus exact shared ranks gives −0.292 [−0.318, −0.266] for the half-hour total and **−1.902 [−2.318, −1.479] for the daily peak**. All 12 trusts improve on both scores. Using 28 equally spaced scenarios for both constructions gives similar differences of −0.300 and −1.838. The peak median bias changes from −16.13 to −3.54 points. The central 80% peak interval moves from 87.7% to 73.3% coverage. Better WIS still leaves material peak undercoverage.

One control randomly permutes whole site trajectories within each ensemble, preserving the temporal dependence of every site and breaking the matching across sites. Matching the sites by donor date lowers the temperature arm's peak WIS by just 0.058 [0.016, 0.104] relative to this control and the half-hour WIS by 0.008 [0.003, 0.013]. Much of the contrast with a common rank survives shuffling. The evidence supports relaxing the requirement that every site and slot occupy the same quantile. It supplies limited evidence for a particular model of cross-site dependence.

## Construction and checks

1. Use the fixed [v2 roster](../../experiments/hospital_forecast_v2/roster.csv) throughout and the [D1 forecast grids](../../experiments/hospital_forecast_v2/forecasts/d01/). A missing or ineligible member excludes the entire target day from scoring for that trust. The forecast issue is 16:30 local on D−1. The script asserts that the newest donor date has ended by issue, hence D−2 at the latest. No partial D−1 observations enter the donor ranks. The oldest of 28 donors is typically 31 calendar days back and can be 169 days back. The newest can be 27 days back. The window counts eligible days and may span gaps.
2. For each model, site and slot rank the 28 donors' observed-minus-median errors divided by the forecast central 80% width, floored at 1% of the site's training mean. Break ties in date order. Assign the current forecast quantile at probability (rank − 0.5) / 28 to that donor scenario using piecewise linear interpolation over the 13 levels with constant tails. Match the same donor date across all sites and slots. The script checks exact preservation of each discretised marginal sample. The interventions on dependence are separate from the underlying marginal model fits.
3. Sum sites at **the same half-hour** within each scenario, then take the maximum of those 48 totals for the peak. Interpolate the ordered scenario values at the seven WIS levels using midpoint probabilities. Under exact shared ranks both summation and the maximum preserve rank order, so the common quantile can be evaluated directly. A second shared-rank control uses the identical 28-point grid. The shuffled control averages scores over eight independent permutations using the same seeds across models.
4. Compute twice the mean pinball loss over the seven levels, average by day and then by trust, and weight trusts equally. Intervals are paired percentiles of 3,999 draws of 14-day calendar blocks resampled jointly across trusts and arms, conditional on saved forecasts and estimated paths. Retain draws containing every trust. All main draws qualify. Sensitivities report the retained count and leave-one-trust-out range. These intervals describe variation over the observed dates. Overlapping donor windows, long gaps, selection on complete outcomes and many exploratory contrasts limit interpretation.

## Stability and limits

On the **same 1,587 trust-days** supporting all three donor lengths, issued temperature minus climatology changes little for half-hour WIS. The peak intervals all include zero. The change between this restricted panel and the main analysis shows that case selection matters.

| Earlier complete days | Half-hour difference [95% interval] | Daily peak difference [95% interval] |
|---|---:|---:|
| 14 | −0.375 [−0.497, −0.271] | −0.2094 [−0.4121, +0.0002] |
| 28 | −0.369 [−0.496, −0.264] | −0.193 [−0.435, +0.053] |
| 56 | −0.371 [−0.496, −0.268] | −0.162 [−0.405, +0.068] |

Keep this as a supplementary, retrospective analysis. It evaluates bottom-up sums of sites already in the benchmark. It provides no comparison with a directly fitted trust-level forecast or a reconciliation method, and no evidence on transfer to unseen trusts. A follow-up should fix the estate boundary, compare a direct aggregate model on matching histories, verify actual meter availability and recalibrate peak distributions on separate dates before testing any threshold policy. Include the fraction of complete days and the duration of donor gaps in any external validation.

## Reproduce

Run `.venv/bin/python -B results/papers/advance_information_audit/hierarchy.py` from the repository root with access to the v2 arrays. [The script](hierarchy.py) writes only [panel counts](hierarchy_panels.csv), [scores](hierarchy_scores.csv) and [paired differences](hierarchy_pairs.csv). Select `donors=28`, `common_56=False` and, for intervals, `block_days=14` for the main tables. In the score file, width and bias use the WIS scale and coverage is in percent. In the pair file, the change is A minus B. `shared_exact` is the analytic common-rank calculation and `shared` the equal-size ensemble control.

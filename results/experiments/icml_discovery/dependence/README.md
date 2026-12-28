# Learning temporal dependence with fixed marginal distributions

The adaptive model reduced composite CRPS by 3.54% on SENSE, 2.87% in Portugal and 1.82% on half-hourly Redset relative to the original forecasts. Against the best conventional method on validation dates, the respective gains were 3.51%, 2.87% and 3.13%. Scalar neural rank calibration gained 2.86%, 5.46% and −0.14% over the original forecasts. The five native fev-bench results range from −0.53% to +0.54%. All five intervals for paired composite differences include zero.

## Forecasts and scores

SENSE uses 28 paths from Chronos-3 Large with issued temperature and historical error ranks. Public panels use 28 recent profiles of the same day type with repetitions and a fallback to all recent profiles on native tasks. Half-hour panels use observations through t−2. Native training labels end by the earliest official forecast origin.

Each of nine proposals rearranges the original 28 values per interval. They use the original ranks, historical levels, common ranks, independent ranks, Gaussian ranks, four-slot blocks or three transformations of historical normal scores. One network assigns nine probabilities, so the resulting 252 weighted paths preserve all empirical marginal distributions. It uses 75 log-transformed forecast summaries, seven weekday indicators and a hidden layer with 24 tanh units and dropout 0.2. We average probabilities across seeds 413, 103 and 1709 after 100 full-batch AdamW steps with learning rate 0.025 and weight decay 0.03.

For independent draws X_a and X_b of a scalar functional from proposals a and b and observation y, exact CRPS equals wᵀQw for weights w and

    Q_ab = (E|X_a − y| + E|X_b − y| − E|X_a − X_b|) / 2.

The composite averages CRPS for the daily peak, daily total divided by interval count and largest absolute adjacent change. We divide each score by its training mean for the historical reference and weight series equally. Individual scores use the original panel normalisation and a factor of 100. The energy score divides Euclidean distances by √T for T intervals.

## Controls

We select conventional methods on the final fifth of training dates after a one-day gap. The analogue shuffle adapts [Schefzik et al. (2013)](https://doi.org/10.1214/13-STS443) and uses ranks of levels or forecast errors from 84 nearby forecasts in median, spread and calendar distance. We pool across series when fewer than 28 prior days exist. The Gaussian controls adapt [Möller et al. (2013)](https://doi.org/10.1002/qj.2009). We shrink centred or uncentred correlations of normal scores towards the pooled estimate with weight 28/(n+28), then mix in the issued rank correlation with weight 0, 0.5 or 1.

The comparison of losses follows [Lakatos (2026), sections 3 and 4.2](https://arxiv.org/pdf/2610.24591). We retain the same network and proposals throughout. Lakatos optimises a rank template. For all unordered interval pairs, rows of D contain the mean absolute changes for each proposal minus the absolute observed changes. The order-one variogram score equals wᵀDDᵀw divided by T(T−1)/2. Each batch checks this against the explicit formula. The method `energy_variogram_fit` gives equal weight to the energy and variogram scores after division by their respective historical training means. The method `combined` averages normalised energy and composite CRPS.

Against the same network trained on the normalised energy and variogram scores, the three-target loss reduced composite CRPS by 1.16% on SENSE and 2.49% in Portugal. The paired score differences were −0.0102 (95% interval −0.0193 to −0.0048) and −0.0238 (−0.0496 to −0.0101). In Portugal this came with higher energy and variogram scores. On ENTSO-E, the joint energy and variogram loss improved both corresponding scores over history, yet raised ramp CRPS by 32%.

The unchanged model lowered energy scores at all 77 SENSE and 64 Portuguese sites. Larger path counts can improve energy scores. A separate approximation sampled 28 paths and restored marginal ranks. Composite gains fell to 2.23% and 0.92%. The 95% intervals use 3,999 paired exponential reweightings of shared 14-day blocks and source clusters, conditional on fitted models. These exploratory tests reuse previously analysed periods without multiplicity adjustment. Native tests have few windows. Redset tasks overlap and both solar tasks use one record.

## Reproduction

Run from the study root with authorised arrays in `results/experiments/icml_spans/local`.

```sh
DIR=results/experiments/icml_discovery/dependence
for name in joint_pool probes objectives round28 classical collect
do
    .venv/bin/python -Bu "$DIR/$name.py"
done
```

The first five scripts accept one task name. The 28-path check defaults to the half-hour panels. `overview.csv` compares forecasts with history and `adaptive_vs_controls.csv` reports paired differences. Positive skill and negative differences favour the candidate. Solar minima have zero reference loss and undefined relative skill.

"""Score equally weighted, joint half-hour scenarios on one complete trust-day."""

import numpy as np
from scipy.spatial.distance import pdist


def _empirical_crps(sorted_draws, observed):
    """CRPS of a discrete uniform distribution along the first axis."""
    members = len(sorted_draws)
    weights = (2 * np.arange(members) + 1 - members) / members**2
    observation_distance = np.abs(sorted_draws - observed).mean(axis=0)
    half_pair_distance = np.einsum("m,m...->...", weights, sorted_draws)
    return np.maximum(observation_distance - half_pair_distance, 0)


def _scalar_scores(draws, observed, prefix):
    ordered = np.sort(draws, axis=0)
    scores = {f"{prefix}_crps_kwh": float(_empirical_crps(ordered, observed).mean())}
    for level in (50, 80, 90):
        # Integer arithmetic gives the inverse CDF order statistic at either endpoint.
        n = len(ordered)
        lower = ordered[((100 - level) * n + 199) // 200 - 1]
        upper = ordered[((100 + level) * n + 199) // 200 - 1]
        scores[f"{prefix}_coverage{level}"] = float(
            np.mean((lower <= observed) & (observed <= upper))
        )
        scores[f"{prefix}_width{level}_kwh"] = float(np.mean(upper - lower))
    return scores


def score_day(scenarios, actual, site_scales):
    """Score coincident load, its daily peak, and cross-site vectors on identical slots.

    `scenarios` has shape (members, ordered half-hours, sites), `actual` is the
    corresponding measured (half-hours, sites) panel in kWh, and `site_scales`
    contains positive training mean half-hour kWh in the same site order. All
    values must be finite. The caller supplies contiguous, complete half-hours
    in elapsed-time order for the target local day, including on DST transitions.

    Aggregate CRPS, coverage and width are averaged over half-hours. Daily peak
    magnitude and timing are computed from each member's sum across sites. The
    earliest maximum defines a peak in the event of a tie. Point timing error
    compares the lower median of member peak times with the observed peak time.
    Coverage is an inclusive fraction. Both normalized scalar CRPS values are
    percentages of the sum of training means.

    Vector scores standardize each site by its training mean. Energy score uses
    Euclidean distance divided by sqrt(number of sites). The order-0.5 variogram
    score averages uniformly over distinct unordered site pairs and is undefined
    for a singleton. Both average over half-hours. Energy score and CRPS use the
    exact issued empirical ensemble distribution, including zero self-distances.
    """
    draws = np.asarray(scenarios, dtype=np.float64)
    readings = np.asarray(actual, dtype=np.float64)
    scales = np.asarray(site_scales, dtype=np.float64)
    if draws.ndim != 3 or 0 in draws.shape:
        raise ValueError("scenarios must have nonempty (members, halfhours, sites) dimensions")
    members, halfhours, sites = draws.shape
    if readings.shape != (halfhours, sites) or scales.shape != (sites,):
        raise ValueError("actual and site_scales must align with the scenario time and site axes")
    if not (np.isfinite(draws).all() and np.isfinite(readings).all() and np.isfinite(scales).all()):
        raise ValueError("joint scores require finite scenarios, observations and scales")
    if np.any(scales <= 0):
        raise ValueError("site training scales must be positive")

    total = draws.sum(axis=2)
    measured = readings.sum(axis=1)
    peak = measured.max()
    scores = _scalar_scores(total, measured, "aggregate")
    scores.update(_scalar_scores(total.max(axis=1), peak, "peak"))
    scores["aggregate_mean_kwh"] = float(measured.mean())
    scores["peak_actual_kwh"] = float(peak)
    scores["site_scale_sum_kwh"] = float(scales.sum())
    for prefix in ("aggregate", "peak"):
        scores[f"{prefix}_ncrps"] = (
            100 * scores[f"{prefix}_crps_kwh"] / scores["site_scale_sum_kwh"]
        )

    peak_times = np.sort(total.argmax(axis=1)) / 2
    observed_peak_time = measured.argmax() / 2
    scores["peak_timing_mae_h"] = float(abs(peak_times[(members - 1) // 2] - observed_peak_time))
    scores["peak_timing_crps_h"] = float(_empirical_crps(peak_times, observed_peak_time))

    scaled = draws / scales
    observed = readings / scales
    distances_to_reading = np.linalg.norm(scaled - observed, axis=2).mean()
    # pdist supplies each cross-member distance once, without an M x M x S tensor.
    pair_sum = sum(pdist(slot_members).sum() for slot_members in np.moveaxis(scaled, 1, 0))
    scores["energy_score"] = float(
        max(distances_to_reading - pair_sum / (halfhours * members**2), 0) / np.sqrt(sites)
    )
    if sites == 1:
        scores["variogram_score"] = np.nan
    else:
        # Iterate over one site axis to bound memory when scoring a complete panel.
        variogram_sum = 0.0
        for i in range(sites - 1):
            member_diff = np.abs(scaled[:, :, i : i + 1] - scaled[:, :, i + 1 :])
            expected = np.sqrt(member_diff).mean(axis=0)
            realized = np.sqrt(np.abs(observed[:, i : i + 1] - observed[:, i + 1 :]))
            variogram_sum += np.square(expected - realized).sum()
        scores["variogram_score"] = float(variogram_sum / (halfhours * sites * (sites - 1) / 2))
    return scores

"""Chronological stacking of Chronos with geographic Gaussian-process estimates of recent load anomalies.

The spatial output used by the demand regression is a leave-one-site-out GP posterior mean
at issue time. We evaluate genuine geography against own-site, global and permuted-site controls.
"""

import argparse

import numpy as np
import pandas as pd
from copula_dates import historical_issues
from design import DATES, load, positions
from engineered_scores import SitePanel
from horizon_design import LEADS, TZ, at_lead, path_for
from spatial import geography
from windows import save_predictions

GP_ARMS = ("gp_raw", "gp", "shuffled", "no_colocation", "gp_profile", "gp_matched_shrink")
ARMS = ("chronos", "clock", "coordinates", "own", "all_sites", *GP_ARMS)
KERNELS = ((4, 15), (8, 60), (12, 180))


def finite_mean(x, axis, minimum):
    n = np.isfinite(x).sum(axis=axis)
    return np.divide(
        np.nansum(x, axis=axis), n, out=np.full(n.shape, np.nan, dtype=float), where=n >= minimum
    )


def origin_fields(y, last):
    """Issue-date raw levels and innovations against up to four previous equivalent weeks."""
    if last < 5 * 336 - 1:
        raise ValueError("Insufficient preceding weeks for the seasonal reference")
    idx = np.arange(last - 335, last + 1)
    recent = y[idx]
    prior = y[idx[None, :] - np.arange(1, 5)[:, None] * 336]
    scale = np.maximum(finite_mean(prior, (0, 1), 336), 0.1)
    normal = finite_mean(prior, 0, 2)
    raw = np.clip(recent / scale, 0, 5)
    innovation = np.clip((recent - normal) / scale, -3, 3)

    def summaries(values):
        day = finite_mean(values[-48:], 0, 24)
        six = finite_mean(values[-12:], 0, 6)
        week = finite_mean(values, 0, 170)
        slope = day - finite_mean(values[:-48], 0, 144)
        return np.stack((six, day, week, slope), axis=1)

    avail = (np.isfinite(recent).sum(0) >= 0.8 * 336) & np.isfinite(recent[-48:]).any(0)
    raw, anomaly = summaries(raw), summaries(innovation)
    raw[~avail], anomaly[~avail] = np.nan, np.nan
    return np.where(np.isfinite(scale), scale, 1), raw, anomaly


def response_similarity(innovations):
    """PSD Gaussian kernel over training-only standardized 24-hour innovation histories."""
    x = innovations[:, :, 1].copy()
    center = finite_mean(x, 0, 2)
    centered = np.where(np.isfinite(x - center), x - center, 0).T
    unit = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-8)
    d2 = np.maximum(0, ((unit[:, None] - unit[None]) ** 2).sum(axis=-1))
    return np.exp(-d2 / max(np.median(d2[np.triu_indices(len(unit), 1)]), 1e-6))


def kriged(values, distance, k, radius, profile=None, minimum_distance=0, actual_distance=None):
    """Simple kriging with Matérn-3/2 covariance, standardized variance 1 and nugget 0.35."""
    actual_distance = distance if actual_distance is None else actual_distance
    u = np.sqrt(3) * distance / radius
    kernel = (1 + u) * np.exp(-u)
    if profile is not None:
        kernel *= profile
    covariance = kernel + 0.35 * np.eye(len(distance))
    eligible = distance >= minimum_distance
    np.fill_diagonal(eligible, False)
    valid = np.isfinite(values).all(axis=2)
    answer = np.zeros_like(values)
    support = np.zeros((*valid.shape, 3))
    # Availability depends only on the current and preceding meter readings.
    masks, ids = np.unique(valid, axis=0, return_inverse=True)
    for i, mask in enumerate(masks):
        origins = np.flatnonzero(ids == i)
        allowed = eligible & mask[None, :]
        donor_count = np.minimum(k, allowed.sum(1))
        for count in np.unique(donor_count[donor_count > 0]):
            sites = np.flatnonzero(donor_count == count)
            order = np.argsort(
                -np.where(allowed[sites], kernel[sites], -np.inf), axis=1, kind="stable"
            )
            donors = order[:, :count]
            c = kernel[sites[:, None], donors]
            w = np.linalg.solve(covariance[donors[:, :, None], donors[:, None, :]], c[:, :, None])[
                :, :, 0
            ]
            prediction = np.einsum("sk,tskf->tsf", w, values[origins[:, None, None], donors])
            answer[np.ix_(origins, sites)] = prediction
            distances = actual_distance[sites[:, None], donors]
            support[np.ix_(origins, sites)] = np.stack(
                (np.full(len(sites), count), distances.mean(1), np.maximum(0, 1 - (w * c).sum(1))),
                axis=1,
            )
            if np.any(donors == sites[:, None]):
                raise AssertionError("A site predicted its own spatial field")
    return answer, support


def training_weights(site, selected):
    counts = np.bincount(site[selected])
    return 1 / counts[site[selected]]


def ridge_predict(x, target, site, train, predict):
    z = x[train]
    y = np.clip(target[train], -1, 1)
    w = training_weights(site, train)
    w /= w.sum()
    center = w @ z
    sd = np.sqrt(w @ (z - center) ** 2)
    sd = np.where(sd > 1e-6, sd, 1)
    z = np.clip((z - center) / sd, -4, 4)
    mean = w @ y
    rhs = z.T @ (w * (y - mean))
    beta = np.linalg.solve(z.T @ (w[:, None] * z) + 0.10 * np.eye(z.shape[1]), rhs)
    return np.clip(mean + np.clip((x[predict] - center) / sd, -4, 4) @ beta, -0.75, 0.75)


def time_splits(history, test, arrays):
    # All leads share the same outcomes when fitting. Purge training labels across the
    # tuning boundary and finish tuning before even the first fourteen-day-ahead test issue.
    latest = at_lead(test, arrays, 14).issue.min()
    closes = (history.day + pd.Timedelta(days=1)).dt.tz_localize(TZ)
    pretest = closes <= latest
    dates = np.sort(history.day[pretest].unique())
    tuning_start = pd.Timestamp(dates[int(2 * len(dates) / 3)])
    earliest_tune = at_lead(history[history.day == tuning_start], arrays, 14).issue.min()
    train = closes <= earliest_tune
    tuning = pretest & (history.day >= tuning_start)
    return train.to_numpy(), tuning.to_numpy(), pretest.to_numpy(), latest


def inputs(arm, core, locations, own, summary):
    base_features = [core]
    for use, channel in [
        (arm != "clock", locations),
        (arm not in {"clock", "coordinates"}, np.nan_to_num(own)),
        (summary is not None, summary),
    ]:
        if use:
            base_features.append(np.repeat(channel, 4, axis=0))
    return np.column_stack(base_features)


def run(study):
    out, keys, arrays = load(study)
    destination = out / "engineering"
    destination.mkdir(exist_ok=True)
    test = keys[keys.split == "test"].reset_index(drop=True)
    history = historical_issues(keys).reset_index(drop=True)
    train_day, tune_day, before_test, earliest_test = time_splits(history, test, arrays)
    panel = SitePanel(test, arrays)
    dist, geo = geography(out)
    coords = geo[["latitude", "longitude"]].to_numpy()
    perm = np.random.default_rng(413).permutation(len(dist))
    shuffled = dist[np.ix_(perm, perm)]
    rows, pairs, selected, support, per_site = [], [], [], [], []
    reconstruction = []
    for h in LEADS:
        kh = at_lead(history, arrays, h)
        kt = at_lead(test, arrays, h)
        combined = pd.concat([kh, kt], ignore_index=True)
        forecast = np.concatenate(
            [
                np.load(path_for(out, "chronos2_load", h, history=True), mmap_mode="r"),
                np.load(path_for(out, "chronos2_load", h), mmap_mode="r"),
            ]
        )
        t, real_slot = positions(combined)
        j = combined.j.to_numpy()
        obs = arrays["y"][t, j[:, None]]
        band = arrays["slot"][t] // 12
        origins, oi = np.unique(combined["last"], return_inverse=True)
        fields = [origin_fields(arrays["y"], o) for o in origins]
        scales, raw_field, seasonal = map(np.stack, zip(*fields, strict=True))
        site_scale = scales[oi, j]
        own = seasonal[oi, j]
        global_sum = np.nansum(seasonal, axis=1)
        global_n = np.isfinite(seasonal).sum(axis=1)
        other_n = global_n[oi] - np.isfinite(own)
        global_peer = (global_sum[oi] - np.nan_to_num(own)) / np.maximum(other_n, 1)
        case = np.arange(len(combined))
        day = combined.day
        holiday = arrays["calendar"][t[:, 0], -1]
        weekend = (day.dt.dayofweek >= 5).to_numpy()
        annual = 2 * np.pi * day.dt.dayofyear.to_numpy() / 365.25
        original_q = forecast[:, :, 6]
        residual = np.where(real_slot, (obs - original_q) / site_scale[:, None], np.nan)
        valid_band, targets, core = [], [], []
        for b in range(4):
            part = real_slot & (band == b)
            valid_band.append(np.sum(part & np.isfinite(obs), axis=1) >= 6)
            targets.append(finite_mean(np.where(part, residual, np.nan), 1, 1))
            qmean = finite_mean(np.where(part, original_q, np.nan), 1, 1) / site_scale
            spread = (forecast[:, :, 11] - forecast[:, :, 1]) / site_scale[:, None]
            width = finite_mean(np.where(part, spread, np.nan), 1, 1)
            phase = np.pi * (b + 0.5) / 2
            core.append(
                np.column_stack(
                    [
                        np.full(len(case), np.sin(phase)),
                        np.full(len(case), np.cos(phase)),
                        weekend,
                        holiday,
                        np.sin(annual),
                        np.cos(annual),
                        np.log1p(site_scale),
                        qmean,
                        width,
                        qmean * weekend,
                        qmean * holiday,
                    ]
                )
            )
        core = np.stack(core, axis=1).reshape(len(case) * 4, -1)
        core = np.nan_to_num(core)
        y = np.stack(targets, axis=1).ravel()
        valid_y = np.stack(valid_band, axis=1).ravel() & np.isfinite(y)
        sites = np.repeat(j, 4)
        scale_row = np.repeat(site_scale, 4)
        elig = kh.eligible.to_numpy()
        train = np.repeat(np.r_[train_day & elig, np.zeros(len(test), bool)], 4) & valid_y
        tune = np.repeat(np.r_[tune_day & elig, np.zeros(len(test), bool)], 4) & valid_y
        pretest = np.repeat(np.r_[before_test & elig, np.zeros(len(test), bool)], 4) & valid_y
        predict = np.repeat(case >= len(kh), 4)
        assert not np.any(predict & (train | tune | pretest)) and not np.any(train & tune)
        profile = response_similarity(seasonal[np.unique(oi[: len(kh)][train_day & elig])])
        w = training_weights(sites, tune)
        # Sites contribute equally to validation MAE of the normalized six-hour band residual.
        w /= w.sum()

        scores = {}
        shrinks = {}
        for arm in ARMS:
            chosen_support = None
            if arm == "chronos":
                pred = forecast[len(kh) :]
            else:
                options = KERNELS if arm in GP_ARMS else [(0, 0)]
                best = np.inf
                for count, radius in options:
                    diagnostic = None
                    summary = global_peer if arm == "all_sites" else None
                    if arm in GP_ARMS:
                        value = raw_field - 1 if arm == "gp_raw" else seasonal
                        estimate, diagnostic = kriged(
                            value,
                            shuffled if arm == "shuffled" else dist,
                            count,
                            radius,
                            profile=profile if arm == "gp_profile" else None,
                            minimum_distance=1.0 if arm == "no_colocation" else 0,
                            actual_distance=dist,
                        )
                        summary = estimate[oi, j]
                    x = inputs(arm, core, coords[j], own, summary)
                    val_pred = ridge_predict(x, y, sites, train, tune)
                    for shrink in (
                        [shrinks["own"]] if arm == "gp_matched_shrink" else (0.25, 0.6, 1.0)
                    ):
                        loss = np.sum(w * np.abs(y[tune] - shrink * val_pred))
                        selected.append(
                            dict(
                                lead=h,
                                model=arm,
                                neighbors=count,
                                range_km=radius,
                                shrink=shrink,
                                validation_scaled_band_mae=loss,
                            )
                        )
                        if loss < best:
                            best, chosen_x, chosen_shrink, choice = loss, x, shrink, (count, radius)
                            chosen_support = diagnostic
                            chosen_field = summary
                shrinks[arm] = chosen_shrink
                shift = (
                    chosen_shrink
                    * ridge_predict(chosen_x, y, sites, pretest, predict)
                    * scale_row[predict]
                )
                case_shift = np.take_along_axis(shift.reshape(-1, 4), band[len(kh) :], axis=1)
                pred = np.maximum(0, forecast[len(kh) :] + case_shift[:, :, None]).astype("float32")
                if arm in {"own", "gp", "gp_profile"}:
                    path = destination / f"d{h:02d}"
                    path.mkdir(exist_ok=True)
                    save_predictions(path, "spatial_" + arm, pred)
                sched = panel.mask.any(1)
                chosen = dict(
                    lead=h,
                    model=arm,
                    neighbors=choice[0],
                    range_km=choice[1],
                    shrink=chosen_shrink,
                    fit_dates=kh.day[train_day & elig].nunique(),
                    validation_dates=kh.day[tune_day & elig].nunique(),
                    last_fit_target=kh.day[train_day & elig].max(),
                    first_validation_issue=kh.issue[tune_day & elig].min(),
                    final_calibration_dates=kh.day[before_test & elig].nunique(),
                    last_calibration_target=kh.day[before_test & elig].max(),
                    earliest_test_issue=earliest_test,
                    nearest_site_median_km=np.median(np.sort(dist, axis=1)[:, 1]),
                    minimum_distance_km=1 if arm == "no_colocation" else 0,
                )
                if chosen_support is not None:
                    d = chosen_support[oi[len(kh) :][sched], j[len(kh) :][sched]]
                    chosen.update(
                        mean_donors=d[:, 0].mean(),
                        mean_donor_distance_km=d[:, 1].mean(),
                        mean_gp_variance=d[:, 2].mean(),
                    )
                if chosen_field is not None:
                    measured = raw_field[oi, j] - 1 if arm == "gp_raw" else own
                    evaluation = np.r_[np.zeros(len(kh), dtype=bool), sched]
                    for channel, label in enumerate(
                        ["6h", "24h", "7d", "24h minus previous six days"]
                    ):
                        ok = (
                            evaluation
                            & np.isfinite(measured[:, channel])
                            & np.isfinite(chosen_field[:, channel])
                        )
                        obs_field = measured[ok, channel]
                        pred_field = chosen_field[ok, channel]
                        site_correlations = []
                        for site in np.unique(j[ok]):
                            site_rows = j[ok] == site
                            if (
                                site_rows.sum() >= 8
                                and min(np.std(obs_field[site_rows]), np.std(pred_field[site_rows]))
                                > 1e-8
                            ):
                                site_correlations.append(
                                    np.corrcoef(obs_field[site_rows], pred_field[site_rows])[0, 1]
                                )
                        reconstruction.append(
                            dict(
                                lead=h,
                                model=arm,
                                channel=label,
                                site_days=int(ok.sum()),
                                sites_with_correlation=len(site_correlations),
                                median_within_site_correlation=np.median(site_correlations),
                                pooled_correlation=np.corrcoef(obs_field, pred_field)[0, 1],
                                mean_square_error=np.mean((obs_field - pred_field) ** 2),
                                zero_forecast_mean_square_error=np.mean(obs_field**2),
                            )
                        )
                support.append(chosen)
            s, block = panel.evaluate(pred)
            scores[arm] = block
            rows.append(dict(lead=h, model=arm, **s))
            for ix, name in enumerate(panel.names):
                actual = panel.total[:, ix].sum()
                per_site.append(
                    dict(
                        lead=h,
                        site=name,
                        model=arm,
                        site_ncrps=100 * block["site_ncrps"][:, ix].sum() / actual,
                        site_nmae=100 * block["site_nmae"][:, ix].sum() / actual,
                        coverage80=100 * block["coverage80"][:, ix].sum() / panel.n[:, ix].sum(),
                    )
                )
        for arm, ref in [(m, "chronos") for m in ARMS if m != "chronos"] + [
            ("coordinates", "clock"),
            ("own", "coordinates"),
            ("all_sites", "own"),
            *((m, "own") for m in GP_ARMS),
            ("gp", "all_sites"),
            ("gp", "gp_raw"),
            ("gp", "shuffled"),
            ("gp", "no_colocation"),
            ("gp_profile", "gp"),
            ("gp_profile", "shuffled"),
        ]:
            pairs.extend(
                dict(lead=h, model=arm, reference=ref, **v)
                for v in panel.compare(scores[arm], scores[ref])
            )
        print(study, h, "complete", flush=True)
    for name, result in [
        ("scores", rows),
        ("paired", pairs),
        ("validation", selected),
        ("support", support),
        ("sites", per_site),
        ("reconstruction", reconstruction),
    ]:
        path = destination / ("spatial_" + name + ".csv")
        temp = path.with_suffix(".tmp")
        pd.DataFrame(result).to_csv(temp, index=False)
        temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", choices=list(DATES), nargs="+")
    for cohort in parser.parse_args().studies:
        run(cohort)

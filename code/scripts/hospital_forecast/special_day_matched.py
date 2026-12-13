"""Pair each exposed date with a clean ordinary date on the same weekday within six weeks.

Within a contrast, dates match one-to-one, maximizing the number of matches and then
minimizing their total calendar distance. Only jointly observed site/clock slots enter.
Scores weight sites equally within each pair and matched dates equally in each contrast.
"""

import argparse

import numpy as np
import pandas as pd
from design import DATES, OUT, load, positions
from horizon_design import LEADS, TZ, at_lead, path_for
from scipy.optimize import linear_sum_assignment
from spatial import LEVELS
from special_day_calendar import OUTSIDE, REGIMES, calendar_for
from uncertainty import crps

NATIVE = np.r_[0.01, np.arange(5, 100, 5) / 100, 0.99]
METRICS = (
    "observed_pct",
    "forecast_pct",
    "bias_pct",
    "mae_pct",
    "crps_pct",
    "coverage80_pct",
    "below80_pct",
    "above80_pct",
    "width80_pct",
)


def match_days(exposed, ordinary, limit=42):
    """Match dates without replacement before inspecting outcomes or model predictions."""
    e = pd.DatetimeIndex(exposed).unique().sort_values()
    n = pd.DatetimeIndex(ordinary).unique().sort_values()
    if not len(e) or not len(n):
        return {}
    offsets = (e.to_numpy()[:, None] - n.to_numpy()).astype("timedelta64[D]").astype(int)
    valid = (e.dayofweek.to_numpy()[:, None] == n.dayofweek.to_numpy()) & (abs(offsets) <= limit)
    if np.any((offsets == 0) & valid):
        raise ValueError("An exposure cannot be its own control")
    # Penalty exceeds the maximum change in total distance over every feasible assignment.
    penalty = (limit + 1) * (len(e) + 1)
    cost = np.where(valid, abs(offsets), 2 * penalty)
    cost = np.hstack([cost, np.full((len(e), len(e)), penalty)])
    rows, cols = linear_sum_assignment(cost)
    return {e[i]: n[j] for i, j in zip(rows, cols, strict=True) if j < len(n)}


def contrasts(calendar):
    """Also include disaggregated literal calendar-day proximity, independent of weekday."""
    bands = {"calendar": calendar.proximity_band, **{r: calendar[r + "_band"] for r in REGIMES}}
    for family, band in bands.items():
        active = band.ne(OUTSIDE)
        starts = active & ~active.shift(fill_value=False)
        episode = pd.Series(calendar.index, index=calendar.index).where(starts).ffill()
        if family == "calendar":
            kinds = {
                "special": calendar.calendar_class.eq("special"),
                "bank holiday": calendar.bank_holiday,
                "Christmas period": calendar.calendar_kind.eq("Christmas period"),
                "working-day proximity": calendar.calendar_class.eq("proximity"),
            }
        else:
            kinds = {"event": calendar[family]}
        kinds.update(
            {
                b: band.eq(b)
                for b in [
                    "1 day before",
                    "2–3 days before",
                    "1 day after",
                    "2–3 days after",
                    "equidistant",
                ]
            }
        )
        kinds["1–3 days before"] = band.str.endswith("before")
        kinds["1–3 days after"] = band.str.endswith("after")
        for group, mask in kinds.items():
            if (mask & ~active).any():
                raise ValueError(f"{family}/{group} includes days outside episode clusters")
            yield family, group, mask, episode


def clock_slots(on_date, slots):
    """Distinguish repeated local times on the autumn clock change."""
    start, n = int(on_date["first"].iloc[0]), int(on_date.n.iloc[0])
    civil = slots[start : start + n].copy()
    unique, first = np.unique(civil, return_index=True)
    if len(unique) < n:
        duplicate = np.ones(n, dtype=bool)
        duplicate[first] = False
        civil[duplicate] += 48
    return civil


def pair_slots(e, n, raw, slots):
    _, left, right = np.intersect1d(e.j, n.j, return_indices=True)
    _, i, k = np.intersect1d(clock_slots(e, slots), clock_slots(n, slots), return_indices=True)
    left_index = e.index.to_numpy()[left, None] * 50 + i
    right_index = n.index.to_numpy()[right, None] * 50 + k
    shared = np.isfinite(raw.flat[left_index]) & np.isfinite(raw.flat[right_index])
    n_per_site = shared.sum(axis=1)
    n_sites = (n_per_site > 0).sum()
    weights = np.broadcast_to(1 / np.maximum(n_per_site, 1)[:, None], shared.shape)[shared]
    if n_sites:
        weights /= n_sites
    return left_index[shared], right_index[shared], weights, n_sites


def prepare_pairs(calendar, keys, raw, slots, all_days):
    by_date = dict(list(keys.groupby("day", sort=True)))
    observed_dates = sorted(by_date)
    clean = calendar.clean_normal & calendar.index.isin(observed_dates)
    if not all_days:
        clean &= calendar.index.isin(keys.loc[keys.scheduled, "day"])
    controls = calendar.index[clean]
    support, pairs, indices = [], [], {}
    for family, group, mask, episodes in contrasts(calendar):
        possible = calendar.index[mask]
        available = possible.intersection(observed_dates)
        selected = match_days(available, controls)
        n_scored = 0
        for day in available:
            control = selected.get(day, pd.NaT)
            rec = dict(
                family=family,
                group=group,
                day=day,
                control=control,
                episode=episodes.loc[day],
                other_family_nearby=bool(calendar.loc[day, "event_types_within_3_days"] > 1),
                status="no same-weekday control allocated",
                sites=0,
                paired_halfhours=0,
            )
            if pd.notna(control):
                key = (day, control)
                if key not in indices:
                    indices[key] = pair_slots(by_date[day], by_date[control], raw, slots)
                left, _, _, ns = indices[key]
                rec.update(
                    sites=ns,
                    paired_halfhours=len(left),
                    status="scored" if ns else "no shared measured slots",
                )
                n_scored += int(ns > 0)
            pairs.append(rec)
        support.append(
            dict(
                family=family,
                group=group,
                calendar_dates=len(possible),
                forecast_dates=len(available),
                eligible_control_dates=len(controls),
                allocated_dates=len(selected),
                scored_dates=n_scored,
            )
        )
    return pd.DataFrame(support), pd.DataFrame(pairs), indices


def score_grids(q, raw, levels, site_mean, evaluated):
    """Compute each metric once for each required site and clock slot in bounded batches."""
    wanted = np.unique(np.concatenate([arr for t in evaluated.values() for arr in t[:2]]))
    row_ids = np.unique(wanted // 50)
    scores = np.full((raw.size, len(METRICS)), np.nan, dtype=np.float32)
    median, lo, hi = [int(np.flatnonzero(np.isclose(levels, p))[0]) for p in (0.50, 0.10, 0.90)]
    for start in range(0, len(row_ids), 384):
        rr = row_ids[start : start + 384]
        grid = q[rr]
        if grid.shape != (len(rr), 50, len(levels)):
            raise ValueError("Forecast grid disagrees with issue manifest")
        y = raw[rr]
        sel = np.isfinite(y)
        y = y[sel].astype("float64")
        pred = grid[sel].astype("float64")
        if not np.isfinite(pred).all():
            raise ValueError("Missing predicted quantile at a valid observation")
        scale = np.broadcast_to(site_mean[rr, None], sel.shape)[sel]
        scale = 100 / scale
        point, lower, upper = pred[:, median], pred[:, lo], pred[:, hi]
        values = (
            y * scale,
            point * scale,
            (point - y) * scale,
            abs(point - y) * scale,
            crps(y, pred, levels) * scale,
            100 * ((y >= lower) & (y <= upper)),
            100 * (y < lower),
            100 * (y > upper),
            (upper - lower) * scale,
        )
        scores[(50 * rr[:, None] + np.arange(50))[sel]] = np.column_stack(values)
    return scores


def summarize_dates(contrast, results, metrics):
    """Cluster matched dates in the same contiguous ±3-day family window together.

    Bootstrap intervals condition on the allocated controls. With fewer than five
    episode clusters, return a leave-one-episode-out range where possible.
    """
    event = results[[m + "_event" for m in metrics]].to_numpy()
    normal = results[[m + "_normal" for m in metrics]].to_numpy()
    delta = event - normal
    _, ep = np.unique(results.episode.to_numpy(), return_inverse=True)
    n = np.bincount(ep)
    sums = np.zeros((len(n), len(metrics)))
    np.add.at(sums, ep, delta)
    interval = np.full((2, len(metrics)), np.nan)
    loo = interval.copy()
    if len(n) >= 2:
        deleted = (delta.sum(axis=0) - sums) / (len(results) - n[:, None])
        loo = np.array([deleted.min(axis=0), deleted.max(axis=0)])
    if len(n) >= 5:
        weights = np.random.default_rng(413).multinomial(
            len(n), np.full(len(n), 1 / len(n)), size=3999
        )
        interval = np.quantile((weights @ sums) / (weights @ n)[:, None], [0.025, 0.975], axis=0)
    return [
        dict(
            **contrast,
            metric=m,
            dates=len(results),
            episodes=len(n),
            median_distance_days=(results.day - results.control).dt.days.abs().median(),
            earlier_controls=int((results.control < results.day).sum()),
            dates_near_other_family=int(results.other_family_nearby.sum()),
            event=event[:, k].mean(),
            ordinary=normal[:, k].mean(),
            difference=delta[:, k].mean(),
            p025=interval[0, k],
            p975=interval[1, k],
            leave_one_episode_out_min=loo[0, k],
            leave_one_episode_out_max=loo[1, k],
            date_difference_p10=np.quantile(delta[:, k], 0.10),
            date_difference_p90=np.quantile(delta[:, k], 0.90),
            positive_dates=int((delta[:, k] > 0).sum()),
        )
        for k, m in enumerate(metrics)
    ]


def run(study, mode):
    out, all_keys, a = load(study)
    dest = out / "special_days"
    dense = mode == "calendar_complete_d1"
    if dense:
        keys = pd.read_parquet(dest / "daily_issues.parquet").reset_index(drop=True)
        allowed = keys.eligible.to_numpy(copy=True)
        specs = [
            (1, "chronos2_load", dest / "daily_native.npy", NATIVE),
            (1, "chronos2_calendar", dest / "daily_calendar_native.npy", NATIVE),
            (1, "chronos2_proximity", dest / "daily_proximity_native.npy", NATIVE),
        ]
    else:
        keys = all_keys[all_keys.split.eq("test")].reset_index(drop=True)
        allowed = np.logical_and.reduce([at_lead(keys, a, h).eligible.to_numpy() for h in LEADS])
        specs = [
            (h, model, path_for(out, model, h), LEVELS)
            for h in LEADS
            for model in ["chronos2_load", "lgb_q_calendar"]
        ]
    positions_, valid = positions(keys)
    raw = a["y"][positions_, keys.j.to_numpy()[:, None]].copy()
    raw[~valid] = np.nan
    allowed &= np.isfinite(raw).any(axis=1)
    timeline = (
        pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert(TZ).tz_localize(None).normalize()
    )
    fitted = (timeline >= DATES[study][0]) & (timeline <= DATES[study][1])
    site_scale = np.nanmean(a["y"][fitted], axis=0, dtype="float64")[keys.j.to_numpy()]
    if not (np.isfinite(site_scale) & (site_scale > 0)).all():
        raise ValueError("Nonpositive training means")
    calendar = calendar_for(study).set_index("day")
    support, day_pairs, indices = prepare_pairs(calendar, keys[allowed], raw, a["slot"], dense)
    meta = {"study": study, "sample": mode}
    records = day_pairs[day_pairs.status.eq("scored")].copy()
    summaries, day_results = [], []
    for h, model, path, levels in specs:
        meta_model = dict(lead=h, model=model, levels=len(levels), **meta)
        q = np.load(path, mmap_mode="r")
        if q.shape != (*raw.shape, len(levels)):
            raise ValueError(f"{path} and issue manifest disagree")
        scored = score_grids(q, raw, levels, site_scale, indices)
        numbers = []
        cache = {}
        for r in records.itertuples():
            pair = (r.day, r.control)
            if pair not in cache:
                left, right, weights, _ = indices[pair]
                cache[pair] = np.r_[weights @ scored[left], weights @ scored[right]]
            numbers.append(cache[pair])
        cols = [m + "_" + side for side in ["event", "normal"] for m in METRICS]
        details = pd.concat(
            [records.reset_index(drop=True), pd.DataFrame(numbers, columns=cols)], axis=1
        )
        if details[cols].isna().any().any():
            raise ValueError("Matched results missing")
        day_results.append(details.assign(**meta_model))
        for (family, group), part in details.groupby(["family", "group"]):
            summary_meta = dict(
                **meta_model,
                family=family,
                group=group,
                sites_min=part.sites.min(),
                sites_max=part.sites.max(),
                paired_halfhours=int(part.paired_halfhours.sum()),
            )
            summaries.extend(summarize_dates(summary_meta, part, METRICS))
    return {
        "summary": pd.DataFrame(summaries),
        "dates": pd.concat(day_results, ignore_index=True),
        "support": support.assign(**meta),
        "allocation": day_pairs.assign(**meta),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", choices=list(DATES), nargs="+", default=list(DATES))
    p.add_argument(
        "--samples",
        choices=["archived_common_leads", "calendar_complete_d1"],
        nargs="+",
        default=["archived_common_leads", "calendar_complete_d1"],
    )
    args = p.parse_args()
    for study in args.studies:
        for mode in args.samples:
            for name, result in run(study, mode).items():
                path = OUT / study / "special_days" / f"matched_{mode}_{name}.csv"
                temp = path.with_suffix(".tmp")
                result.to_csv(temp, index=False)
                temp.replace(path)
            print(study, mode, "complete", flush=True)


if __name__ == "__main__":
    main()

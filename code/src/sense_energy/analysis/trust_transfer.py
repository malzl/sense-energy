"""Paired held-out trust scoring on observed, enrolled sites.

Site nMAE gives each site equal weight after summing absolute error and load on
matched half-hours. Trust peak and physical site battery scores require a full
Europe/London civil day, including 46- and 50-period clock-change days. A
trust's coincident load is the sum of its enrolled sites in each half-hour.
The eligible trust-day set is shared by direct and bottom-up peak forecasts.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations

import numpy as np
import pandas as pd

from . import flexibility as fx

ZONE = "Europe/London"
N_BOOT = 2000
SITE_KEYS = ["site", "trust", "method"]
PEAK_KEYS = ["trust", "method", "route"]
PEAK_METRICS = ("peak_nmae_pct", "peak_mae_kw", "timing_mae_hours", "peak_within_1h_pct")
SITE_METRICS = ("site_nmae_pct", "battery_captured_pct", "battery_peak_reduction_pct")


def _align(wide, index, columns):
    if not isinstance(wide.index, pd.DatetimeIndex) or wide.index.tz is None:
        raise ValueError("Supply a timezone-aware half-hour index")
    if not wide.index.is_unique or not wide.columns.is_unique:
        raise ValueError("Duplicate timestamps or columns in a scoring input")
    return wide.reindex(index=index, columns=columns).to_numpy(dtype=float)


def _direct_peak_frame(peaks, trusts):
    if peaks is None or peaks.empty:
        return {}
    df = peaks.copy()
    df["day"] = pd.to_datetime(df["day"])
    if df["day"].dt.tz is not None or (df["day"] != df["day"].dt.normalize()).any():
        raise ValueError("direct_peaks.day must be a timezone-naive civil date")
    if df.duplicated(["method", "day", "trust"]).any():
        raise ValueError("Multiple direct peak forecasts for a trust, day and method")
    return {
        method: (
            group.pivot(index="day", columns="trust", values="peak_kw").reindex(columns=trusts),
            group.pivot(index="day", columns="trust", values="peak_slot").reindex(columns=trusts),
        )
        for method, group in df.groupby("method")
    }


def _peak_row(day, trust, method, route, actual, peak, slot, members):
    """Earliest predicted maximum vs the nearest tied actual maximum, in elapsed hours."""
    truth = actual.max()
    maxima = np.flatnonzero(actual == truth)
    timing = 0.5 * np.abs(maxima - slot).min() if len(maxima) < len(actual) else np.nan
    return {
        "day": day,
        "trust": trust,
        "method": method,
        "route": route,
        "members": members,
        "actual_peak_kw": truth,
        "predicted_peak_kw": peak,
        "actual_first_peak_slot": maxima[0],
        "actual_tied_slots": len(maxima),
        "predicted_peak_slot": slot,
        "peak_abs_error_kw": abs(peak - truth),
        "timing_abs_error_hours": timing,
    }


def _trust_metrics(peak_days):
    values = []
    for (trust, method, route), g in peak_days.groupby(PEAK_KEYS):
        true_total = g["actual_peak_kw"].sum()
        timing = g["timing_abs_error_hours"].dropna()
        values.append(
            dict(
                trust=trust,
                method=method,
                route=route,
                members=g["members"].iloc[0],
                trust_days=len(g),
                timing_days=len(timing),
                peak_nmae_pct=100 * g["peak_abs_error_kw"].sum() / true_total
                if true_total > 0
                else np.nan,
                peak_mae_kw=g["peak_abs_error_kw"].mean(),
                timing_mae_hours=timing.mean(),
                peak_within_1h_pct=100 * (timing <= 1).mean(),
            )
        )
    return pd.DataFrame(
        values, columns=PEAK_KEYS + ["members", "trust_days", "timing_days", *PEAK_METRICS]
    )


def _estimates(components, descriptors):
    """Bootstrap trust clusters, preserving the requested site or kW weighting."""
    summaries, contrasts = [], []
    rng = np.random.default_rng(20261124)
    for (scope, metric), g in components.groupby(["scope", "metric"]):
        totals = g.pivot(index="trust", columns=["method", "route"], values="num")
        counts = g.pivot(index="trust", columns=["method", "route"], values="den")
        methods = list(totals.columns)
        # All policy contrasts use identical clusters. A cluster can have zero
        # eligible days for a metric; its zero numerator and denominator carry no weight.
        present = (counts.fillna(0) > 0).all(axis=1)
        totals, counts = totals[present], counts[present]
        if totals.empty:
            continue
        a, b = totals.to_numpy(), counts.to_numpy()
        point = a.sum(axis=0) / b.sum(axis=0)
        sample = rng.integers(len(a), size=(N_BOOT, len(a)))
        sims = a[sample].sum(axis=1) / b[sample].sum(axis=1)
        for j, (method, route) in enumerate(methods):
            lo, hi = np.quantile(sims[:, j], [0.025, 0.975]) if len(a) >= 2 else (np.nan, np.nan)
            summaries.append(
                dict(
                    scope=scope,
                    metric=metric,
                    method=method,
                    route=route,
                    estimate=point[j],
                    lo=lo,
                    hi=hi,
                    trusts=len(a),
                )
            )
        for i, j in combinations(range(len(methods)), 2):
            left, right = methods[i], methods[j]
            # Preserve all paired contrasts: distinct direct peak models need
            # not share a naming convention with profile/GBM/Chronos forecasts.
            delta = sims[:, i] - sims[:, j]
            lo, hi = np.quantile(delta, [0.025, 0.975]) if len(a) >= 2 else (np.nan, np.nan)
            contrasts.append(
                dict(
                    scope=scope,
                    metric=metric,
                    method=left[0],
                    route=left[1],
                    reference=right[0],
                    reference_route=right[1],
                    difference=point[i] - point[j],
                    lo=lo,
                    hi=hi,
                    trusts=len(a),
                )
            )
    summary = pd.DataFrame(
        summaries, columns=["scope", "metric", "method", "route", "estimate", "lo", "hi", "trusts"]
    )
    if len(summary):
        summary = summary.merge(
            descriptors, on=["scope", "metric"], how="left", validate="many_to_one"
        )
    pairs = pd.DataFrame(
        contrasts,
        columns=[
            "scope",
            "metric",
            "method",
            "route",
            "reference",
            "reference_route",
            "difference",
            "lo",
            "hi",
            "trusts",
        ],
    )
    return summary, pairs


def summarise_transfer(site_scores, trust_scores, multi_trusts):
    """Assemble study metrics and paired intervals; can also score a subset of whole trusts."""
    rows, counts = [], []
    for scope, sites, trusts in [
        ("all", site_scores, trust_scores),
        (
            "multi_site_trusts",
            site_scores[site_scores.trust.isin(multi_trusts)],
            trust_scores[trust_scores.trust.isin(multi_trusts)],
        ),
    ]:
        for metric in SITE_METRICS:
            use = (
                sites[sites.site_nmae_pct.notna()]
                if metric == "site_nmae_pct"
                else sites[sites.battery_days > 0]
            )
            for (tr, method), g in use.groupby(["trust", "method"]):
                if metric == "site_nmae_pct":
                    num, den = g.site_nmae_pct.sum(), len(g)
                else:
                    num = 100 * g.achieved_cut_kw.sum()
                    den = (
                        g.perfect_cut_kw.sum()
                        if metric == "battery_captured_pct"
                        else g.uncontrolled_peak_kw.sum()
                    )
                rows.append((scope, metric, tr, method, "site", num, den))
            unique = use.drop_duplicates(["trust", "site"])
            counts.append(
                (
                    scope,
                    metric,
                    len(unique),
                    int(unique.battery_days.sum())
                    if metric != "site_nmae_pct"
                    else int(unique.observed_slots.sum()),
                )
            )
        for metric in PEAK_METRICS:
            use = trusts[trusts[metric].notna()]
            for row in use.itertuples(index=False):
                rows.append(
                    (scope, metric, row.trust, row.method, row.route, getattr(row, metric), 1)
                )
            unique = use.drop_duplicates("trust")
            counts.append(
                (
                    scope,
                    metric,
                    len(unique),
                    int(
                        unique[
                            "timing_days"
                            if metric in ("timing_mae_hours", "peak_within_1h_pct")
                            else "trust_days"
                        ].sum()
                    ),
                )
            )
    components = pd.DataFrame(
        rows, columns=["scope", "metric", "trust", "method", "route", "num", "den"]
    )
    descriptors = pd.DataFrame(counts, columns=["scope", "metric", "units", "observations"])
    return _estimates(components, descriptors)


def weighted_peak_sensitivity(trust_scores: pd.DataFrame, peak_days: pd.DataFrame) -> pd.DataFrame:
    """Compare equal-trust peak averages against trust-days-weighted and peak-kW-weighted
    aggregates so low-completion trusts (e.g. 9 observed days) do not distort conclusions."""
    rows = []
    if peak_days.empty:
        return pd.DataFrame(
            columns=[
                "method",
                "route",
                "equal_trust_peak_nmae_pct",
                "kw_weighted_peak_nmae_pct",
                "days_weighted_peak_nmae_pct",
                "equal_trust_timing_mae_hours",
                "days_weighted_timing_mae_hours",
                "peak_bias_pct",
                "underpredicted_days_pct",
            ]
        )
    for (method, route), g in peak_days.groupby(["method", "route"]):
        ts = trust_scores[(trust_scores.method == method) & (trust_scores.route == route)]
        tot_act = g["actual_peak_kw"].sum()
        tot_err = g["peak_abs_error_kw"].sum()
        bias = (
            100 * (g["predicted_peak_kw"] - g["actual_peak_kw"]).sum() / tot_act
            if tot_act > 0
            else np.nan
        )
        under = 100 * float((g["predicted_peak_kw"] < g["actual_peak_kw"]).mean())
        w_days = ts["trust_days"].to_numpy(dtype=float)
        p_nmae = ts["peak_nmae_pct"].to_numpy(dtype=float)
        ok_p = np.isfinite(p_nmae) & (w_days > 0)
        t_timing = g["timing_abs_error_hours"].dropna()
        rows.append(
            dict(
                method=method,
                route=route,
                equal_trust_peak_nmae_pct=float(ts["peak_nmae_pct"].mean()),
                kw_weighted_peak_nmae_pct=float(100 * tot_err / tot_act) if tot_act > 0 else np.nan,
                days_weighted_peak_nmae_pct=(
                    float(np.average(p_nmae[ok_p], weights=w_days[ok_p])) if ok_p.any() else np.nan
                ),
                equal_trust_timing_mae_hours=float(ts["timing_mae_hours"].mean()),
                days_weighted_timing_mae_hours=float(t_timing.mean()) if len(t_timing) else np.nan,
                peak_bias_pct=float(bias),
                underpredicted_days_pct=under,
            )
        )
    return pd.DataFrame(rows)


def seasonal_completion_audit(coverage: pd.DataFrame) -> pd.DataFrame:
    """Monthly multi-site trust-day completion rates to expose non-random seasonal attrition."""
    multi = coverage[coverage["members"] > 1].copy()
    if multi.empty:
        return pd.DataFrame(
            columns=["year_month", "scheduled_trust_days", "scored_trust_days", "completion_pct"]
        )
    multi["year_month"] = pd.to_datetime(multi["day"]).dt.strftime("%Y-%m")
    out = multi.groupby("year_month", as_index=False).agg(
        scheduled_trust_days=("scored", "size"),
        scored_trust_days=("scored", "sum"),
    )
    out["completion_pct"] = 100 * out["scored_trust_days"] / out["scheduled_trust_days"]
    return out


def model_confidence_set(
    site_scores: pd.DataFrame,
    methods: list[str],
    metric: str = "site_nmae_pct",
    n_boot: int = N_BOOT,
    seed: int = 20261124,
) -> pd.DataFrame:
    """Hansen, Lunde & Nason (2011) T_max step-down Model Confidence Set over whole-trust
    clusters, controlling family-wise error across simultaneous model comparisons."""
    lower_better = metric == "site_nmae_pct"
    sub = site_scores[site_scores["method"].isin(methods)].copy()
    rows_comp = []
    for (tr, m), g in sub.groupby(["trust", "method"]):
        if metric == "site_nmae_pct":
            v = g["site_nmae_pct"].dropna()
            if len(v):
                rows_comp.append((tr, m, float(v.sum()), float(len(v))))
        else:
            den = g["perfect_cut_kw"].sum()
            if den > 0:
                # Convert utility to loss (-capture %) so lower is always better
                rows_comp.append((tr, m, float(-100 * g["achieved_cut_kw"].sum()), float(den)))
    comp = pd.DataFrame(rows_comp, columns=["trust", "method", "num", "den"])
    piv_n = comp.pivot(index="trust", columns="method", values="num")
    piv_d = comp.pivot(index="trust", columns="method", values="den")
    present = (piv_d.fillna(0) > 0).all(axis=1)
    piv_n, piv_d = piv_n.loc[present, methods], piv_d.loc[present, methods]
    if len(piv_n) < 2:
        return pd.DataFrame({"method": methods, "mcs_p_value": np.nan, "in_mcs_95": True})

    a, b = piv_n.to_numpy(), piv_d.to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(a), size=(n_boot, len(a)))
    boot_loss = a[draws].sum(axis=1) / b[draws].sum(axis=1)  # B x M
    obs_loss = a.sum(axis=0) / b.sum(axis=0)  # M

    active = list(range(len(methods)))
    p_mcs = {}
    current_p = 0.0
    while len(active) > 1:
        idx = np.array(active)
        l_obs = obs_loss[idx]
        l_boot = boot_loss[:, idx]
        d_bar = l_obs - l_obs.mean()  # excess loss relative to active-set average
        d_boot_centered = (l_boot - l_boot.mean(axis=1, keepdims=True)) - d_bar[None, :]
        se = np.maximum(np.std(d_boot_centered, axis=0, ddof=1), 1e-12)
        t_obs = d_bar / se
        t_max_obs = float(np.max(t_obs))
        t_max_boot = np.max(d_boot_centered / se[None, :], axis=1)
        step_p = float(np.mean(t_max_boot >= t_max_obs))
        current_p = max(current_p, step_p)
        worst_local = int(np.argmax(t_obs))
        worst_global = active.pop(worst_local)
        p_mcs[methods[worst_global]] = round(current_p, 4)
    p_mcs[methods[active[0]]] = 1.0
    return pd.DataFrame(
        [
            {
                "metric": metric if lower_better else "battery_captured_pct",
                "method": m,
                "mcs_p_value": p_mcs[m],
                "in_mcs_95": bool(p_mcs[m] >= 0.05),
            }
            for m in methods
        ]
    )


def score_transfer(
    actual_kw: pd.DataFrame,
    site_forecasts_kw: Mapping[str, pd.DataFrame],
    trust_by_site: pd.Series,
    direct_forecasts_kw: Mapping[str, pd.DataFrame],
    hardware_kw: pd.Series,
    *,
    split: str,
    direct_peaks: pd.DataFrame | None = None,
    dispatch_forecasts_kw: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Score a fixed membership and scheduled evaluation index. All loads and powers are kW.

    Missing timestamps/columns in forecasts align to missing. Hardware is fixed
    before evaluation by the caller and must be a positive rated kW per site.
    Direct peak-only forecasts take columns trust, day, method, peak_kw,
    peak_slot (elapsed half-hours from local midnight). Flat observed trust-day
    profiles contribute to magnitude only. A scalar direct forecast cannot
    drive physical batteries and is used only for trust peak scores.
    """
    if not site_forecasts_kw or not len(trust_by_site) or actual_kw.empty:
        raise ValueError("Supply evaluated sites, target timestamps and at least one site forecast")
    if not trust_by_site.index.is_unique or trust_by_site.isna().any():
        raise ValueError("Each enrolled site requires exactly one trust")
    index = actual_kw.index.sort_values()
    sites = trust_by_site.index
    y = _align(actual_kw, index, sites)
    index = index.tz_convert("UTC")
    if (index != index.floor("30min")).any():
        raise ValueError("Target periods must start on an exact half-hour")
    methods = list(site_forecasts_kw)
    forecasts = {m: _align(f, index, sites) for m, f in site_forecasts_kw.items()}
    dispatch = {
        m: _align(dispatch_forecasts_kw[m], index, sites)
        if (dispatch_forecasts_kw is not None and m in dispatch_forecasts_kw)
        else forecasts[m]
        for m in methods
    }
    trusts = pd.Index(trust_by_site.unique())
    members = {trust: np.flatnonzero((trust_by_site == trust).to_numpy()) for trust in trusts}
    aggregate = {m: _align(f, index, trusts) for m, f in direct_forecasts_kw.items()}
    peaks = _direct_peak_frame(direct_peaks, trusts)
    if set(peaks) & set(aggregate):
        raise ValueError("Use distinct method names for direct profiles and peak-only forecasts")
    power = hardware_kw.reindex(sites).to_numpy(dtype=float)
    valid = np.isfinite(y) & (y >= 0)
    common = valid.copy()
    for f in forecasts.values():
        common &= np.isfinite(f)
    slot_counts = common.sum(axis=0)
    consumption = np.where(common, y, 0).sum(axis=0)
    point = []
    for m, f in forecasts.items():
        ae = np.where(common, np.abs(f - y), 0).sum(axis=0)
        point.append(
            pd.DataFrame(
                dict(
                    site=sites,
                    trust=trust_by_site.to_numpy(),
                    method=m,
                    observed_slots=slot_counts,
                    demand_kw_sum=consumption,
                    abs_error_kw_sum=ae,
                    site_nmae_pct=np.divide(
                        100 * ae,
                        consumption,
                        out=np.full(len(sites), np.nan),
                        where=consumption > 0,
                    ),
                )
            )
        )
    site_scores = pd.concat(point, ignore_index=True)

    local_days = index.tz_convert(ZONE).tz_localize(None).normalize()
    by_day = pd.Series(np.arange(len(index)), index=local_days).groupby(level=0)
    # Batch the physical simulation by civil-day length; the threshold solver
    # accepts a matrix of site-days and executes the exact project controller.
    simulations = {}
    trust_days, coverage = [], []
    for day, positions in by_day:
        pos = positions.to_numpy()
        start = day.tz_localize(ZONE)
        stop = (day + pd.DateOffset(days=1)).tz_localize(ZONE)
        grid = pd.date_range(start, stop, inclusive="left", freq="30min").tz_convert("UTC")
        whole = grid.equals(index[pos])
        complete = common[pos].all(axis=0) & whole
        eligible = np.flatnonzero(complete & np.isfinite(power) & (power > 0))
        if len(eligible):
            simulations.setdefault(len(pos), []).append((day, pos, eligible))
        for t, tr in enumerate(trusts):
            members_t = members[tr]
            actual_ok = bool(whole and valid[pos][:, members_t].all())
            site_ok = bool(complete[members_t].all())
            options = {}
            if site_ok:
                for m, f in forecasts.items():
                    curve = f[pos][:, members_t].sum(axis=1)
                    options[m, "bottom_up"] = (float(curve.max()), int(curve.argmax()))
                for m, f in aggregate.items():
                    curve = f[pos, t]
                    if np.isfinite(curve).all():
                        options[m, "direct"] = (float(curve.max()), int(curve.argmax()))
                for m, (val, slot) in peaks.items():
                    if day in val.index:
                        v, s = val.loc[day, tr], slot.loc[day, tr]
                        if np.isfinite(v) and np.isfinite(s):
                            if int(s) != s or not 0 <= s < len(grid):
                                raise ValueError(
                                    f"Invalid direct peak slot {s} on {day.date()} for {tr}"
                                )
                            options[m, "direct"] = (float(v), int(s))
            scored = len(options) == len(methods) + len(aggregate) + len(peaks)
            coverage.append((day, tr, len(members_t), len(grid), whole, actual_ok, site_ok, scored))
            if scored:
                truth = y[pos][:, members_t].sum(axis=1)
                for (m, route), (v, s) in options.items():
                    trust_days.append(_peak_row(day, tr, m, route, truth, v, s, len(members_t)))
    battery = []
    for batches in simulations.values():
        indices = np.concatenate(
            [np.broadcast_to(pos, (len(ids), len(pos))) for _, pos, ids in batches]
        )
        ids = np.concatenate([ids for _, _, ids in batches])
        days = np.concatenate([np.repeat(day, len(ids)) for day, _, ids in batches])
        truth = y[indices, ids[:, None]]
        kw = power[ids]
        kwh = fx.DURATION_H * kw
        raw_peak = truth.max(axis=1)
        ideal = raw_peak - fx.plan_threshold(truth, kw, kwh)
        for m in forecasts:
            f_disp = dispatch[m]
            target = fx.plan_threshold(np.maximum(f_disp[indices, ids[:, None]], 0), kw, kwh)
            achieved = raw_peak - fx.realised_peak(target, truth, kw, kwh)
            battery.append(
                pd.DataFrame(
                    dict(
                        day=days,
                        site=sites[ids],
                        trust=trust_by_site.to_numpy()[ids],
                        method=m,
                        uncontrolled_peak_kw=raw_peak,
                        perfect_cut_kw=ideal,
                        achieved_cut_kw=achieved,
                    )
                )
            )
    bat_cols = ["uncontrolled_peak_kw", "perfect_cut_kw", "achieved_cut_kw"]
    battery = (
        pd.concat(battery, ignore_index=True)
        if battery
        else pd.DataFrame(columns=["day", *SITE_KEYS, *bat_cols])
    )
    totals = (
        battery.groupby(SITE_KEYS)
        .agg(battery_days=("day", "size"), **{c: (c, "sum") for c in bat_cols})
        .reset_index()
    )
    site_scores = site_scores.merge(totals, on=SITE_KEYS, how="left")
    site_scores[bat_cols] = site_scores[bat_cols].astype(float).fillna(0)
    site_scores["battery_days"] = site_scores["battery_days"].astype(float).fillna(0).astype(int)
    peak_days = pd.DataFrame(
        trust_days,
        columns=[
            "day",
            *PEAK_KEYS,
            "members",
            "actual_peak_kw",
            "predicted_peak_kw",
            "actual_first_peak_slot",
            "actual_tied_slots",
            "predicted_peak_slot",
            "peak_abs_error_kw",
            "timing_abs_error_hours",
        ],
    )
    trust_scores = _trust_metrics(peak_days)
    summary, contrasts = summarise_transfer(
        site_scores, trust_scores, {tr for tr, ids in members.items() if len(ids) > 1}
    )
    tables = dict(
        site_scores=site_scores,
        trust_scores=trust_scores,
        trust_days=peak_days,
        battery_days=battery,
        summary=summary,
        paired=contrasts,
        coverage=pd.DataFrame(
            coverage,
            columns=[
                "day",
                "trust",
                "members",
                "expected_slots",
                "complete_grid",
                "all_actual",
                "all_site_forecasts_and_actual",
                "scored",
            ],
        ),
    )
    return {name: table.assign(split=split) for name, table in tables.items()}

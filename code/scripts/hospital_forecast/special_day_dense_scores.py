"""Score calendar-complete D1 hospital forecasts on their shared, originally observed outcomes.

Per-site scores divide by observed demand within the reported stratum. Exposure and absolute
loss shares pool raw half-hours and kWh. Block intervals resample complete 14-day calendar blocks
across all sites, conditioning on all active sites retaining positive demand. The leave-one-date
range also holds the active site set fixed. These sensitivities share support within each contrast.
"""

import argparse

import numpy as np
import pandas as pd
from design import DATES, OUT, positions
from horizon_design import TZ
from spatial import LEVELS
from special_day_calendar import calendar_for
from special_day_scores import groups_for
from uncertainty import crps

NATIVE = np.r_[0.01, np.arange(1, 20) / 20, 0.99]
FILES = {
    "chronos2_load": ("daily_native", NATIVE),
    "chronos2_calendar": ("daily_calendar_native", NATIVE),
    "chronos2_proximity": ("daily_proximity_native", NATIVE),
    "chronos2_load_common13": ("daily_common", LEVELS),
    "chronos2_calendar_common13": ("daily_calendar_common", LEVELS),
    "chronos2_proximity_common13": ("daily_proximity_common", LEVELS),
    "lgb_q_calendar": ("daily_lgb_calendar", LEVELS),
    "lgb_q_proximity": ("daily_lgb_proximity", LEVELS),
}
COLS = [
    "rows",
    "actual_sum",
    "abs_error_sum",
    "error_sum",
    "crps_sum",
    "below80_sum",
    "above80_sum",
    "width80_sum",
]
CONTRASTS = [
    ("chronos2_calendar", "chronos2_load"),
    ("chronos2_proximity", "chronos2_calendar"),
    ("lgb_q_proximity", "lgb_q_calendar"),
    ("lgb_q_calendar", "chronos2_calendar_common13"),
    ("lgb_q_calendar", "chronos2_load_common13"),
    ("lgb_q_proximity", "chronos2_proximity_common13"),
]


def groups(cal):
    yield "all", "all", np.ones(len(cal), bool)
    yield from groups_for(cal)
    for is_weekend, label in [(False, "normal weekday"), (True, "normal weekend")]:
        yield (
            "ordinary_weekpart",
            label,
            cal.calendar_class.eq("normal") & cal.weekend.eq(is_weekend),
        )


def summarize(totals):
    """Collapse an array of site by metric totals, weighting site-normalized metrics equally."""
    sums = totals.sum(axis=0)
    n, demand, absolute, error, score, below, above, width = sums
    positive = totals[:, 1] > 0
    active = totals[positive]
    norm = 100 * (active[:, 2:5] / active[:, [1]]).mean(axis=0) if positive.any() else [np.nan] * 3
    return dict(
        rows=int(n),
        sites=int((totals[:, 0] > 0).sum()),
        positive_demand_sites=int(positive.sum()),
        site_nmae=norm[0],
        site_bias=norm[1],
        site_ncrps=norm[2],
        mean_actual_kwh=demand / n,
        mae_kwh=absolute / n,
        bias_kwh=error / n,
        crps_kwh=score / n,
        coverage80=100 * (n - below - above) / n,
        below80=100 * below / n,
        above80=100 * above / n,
        width80_kwh=width / n,
    )


def cells(ix, weights, size):
    return np.column_stack([np.bincount(ix, weights=weight, minlength=size) for weight in weights])


def read_forecast(path, levels, mask, actual):
    arr = np.load(path, mmap_mode="r")
    if arr.shape != (*mask.shape, len(levels)):
        raise ValueError(f"{path} forecast shape {arr.shape} differs from manifest/grid")
    pred = arr[mask]
    if not np.isfinite(pred).all():
        raise ValueError(f"Missing forecast on the common target for {path}")
    lo, point, hi = [pred[:, levels.tolist().index(tau)] for tau in (0.1, 0.5, 0.9)]
    err = point - actual
    return [
        np.ones(len(actual)),
        actual,
        abs(err),
        err,
        crps(actual, pred, levels),
        actual < lo,
        actual > hi,
        hi - lo,
    ]


def compare(study, dates, matrices, pairs, dimension, group):
    # Matrices have shape (observed dates, sites, metrics) and structural zeros for absent sites.
    first = next(iter(matrices.values()))
    days, n_sites, _ = first.shape
    actual = first[:, :, 1]
    count = first[:, :, 0].sum(axis=1)
    active = actual.sum(axis=0) > 0
    actual = actual[:, active]
    bix, labels = pd.factorize((dates - pd.Timestamp(DATES[study][4])).days // 14, sort=True)
    nblocks = len(labels)
    draws = np.random.default_rng(413).multinomial(nblocks, np.full(nblocks, 1 / nblocks), size=999)
    blocks = np.eye(nblocks)[bix].T
    den = blocks @ actual
    den_boot = draws @ den
    present = (den_boot > 0).all(axis=1)
    den_omit = actual.sum(axis=0) - actual
    present_omit = (den_omit > 0).all(axis=1)
    for model, ref in pairs:
        diff = matrices[model] - matrices[ref]
        # Count and actual columns must match for all models on the same origin and target.
        if diff[:, :, :2].any() or diff.shape[:2] != (days, n_sites):
            raise ValueError("Unpaired dense forecasts")
        for metric, ix in [
            ("site_nmae", 2),
            ("site_bias", 3),
            ("site_ncrps", 4),
            ("coverage80", None),
        ]:
            if ix is None:
                value = -(diff[:, :, 5:7].sum(axis=(1, 2)))
                numer_block = blocks @ value
                change = 100 * value.sum() / count.sum()
                boot = 100 * (draws @ numer_block) / (draws @ (blocks @ count))
                keep = (count.sum() - count) > 0
                omit = 100 * (value.sum() - value[keep]) / (count.sum() - count[keep])
            else:
                value = diff[:, active, ix]
                change = 100 * (value.sum(axis=0) / actual.sum(axis=0)).mean()
                boot = 100 * ((draws[present] @ (blocks @ value)) / den_boot[present]).mean(axis=1)
                omit = 100 * (
                    (value.sum(axis=0) - value[present_omit]) / den_omit[present_omit]
                ).mean(axis=1)
            lo, hi = (
                np.quantile(boot, [0.025, 0.975])
                if nblocks >= 4 and len(boot) >= 100
                else [np.nan] * 2
            )
            yield dict(
                study=study,
                lead=1,
                model=model,
                reference=ref,
                dimension=dimension,
                group=group,
                metric=metric,
                change=change,
                lo=lo,
                hi=hi,
                blocks14=nblocks,
                dates=days,
                usable_bootstrap_draws=len(boot) if nblocks >= 4 else 0,
                leave_one_date_min=omit.min() if len(omit) else np.nan,
                leave_one_date_max=omit.max() if len(omit) else np.nan,
                leave_one_date_usable=len(omit),
            )


def run(study, models):
    out = OUT / study
    dest = out / "special_days"
    keys = pd.read_parquet(dest / "daily_issues.parquet")
    cal = calendar_for(study)
    days = pd.DatetimeIndex(cal.day)
    site_ix, site_names = pd.factorize(keys.site, sort=True)
    day_ix = days.get_indexer(keys.day)
    if (day_ix < 0).any() or keys.duplicated(["day", "site"]).any():
        raise ValueError("Dense manifest and local calendar disagree")
    target, valid = positions(keys)
    with np.load(out / "panel.npz") as a:
        raw = a["y"][target, keys.j.to_numpy()[:, None]]
        utc = pd.to_datetime(a["utc"], unit="ns", utc=True)
    mask = valid & np.isfinite(raw)
    row, col = np.nonzero(mask)
    actual = raw[mask].astype("float64")
    hour = utc.tz_convert(TZ).hour.to_numpy()[target[row, col]]
    labels = list(groups(cal))
    scores, individual, hourly, paired, details = [], [], [], [], []
    dates_by_model = {}
    ns = len(site_names)
    for model in models:
        filename, levels = FILES[model]
        data = read_forecast(dest / (filename + ".npy"), levels, mask, actual)
        site_day = cells(row, data, len(keys))
        total_n, _, total_abs = site_day.sum(axis=0)[:3]
        # Map exactly once to date x site. Missing site-days have zero count.
        matrix = np.zeros((len(days), ns, len(COLS)))
        matrix[day_ix, site_ix] = site_day
        dates_by_model[model] = matrix
        site_rows = pd.DataFrame(site_day, columns=COLS)
        site_rows.insert(0, "site", keys.site)
        site_rows.insert(0, "day", keys.day)
        site_rows.insert(0, "model", model)
        site_rows["rows"] = site_rows.rows.astype(int)
        details.append(site_rows.loc[site_rows.rows > 0])
        if model == "chronos2_load":
            hours = cells(row * 24 + hour, data, len(keys) * 24).reshape(len(keys), 24, len(COLS))
        for dim, label, take in labels:
            take = np.asarray(take)
            mats = matrix[take]
            counts = mats[:, :, 0]
            if not counts.any():
                continue
            by_site = mats.sum(axis=0)
            meta = dict(study=study, lead=1, model=model, dimension=dim, group=label)
            sums = summarize(by_site)
            scores.append(
                dict(
                    **meta,
                    dates=int((counts.sum(axis=1) > 0).sum()),
                    calendar_dates=take.sum(),
                    site_days=int((counts > 0).sum()),
                    **sums,
                    exposure_pct=100 * sums["rows"] / total_n,
                    abs_loss_share_pct=100 * by_site[:, 2].sum() / total_abs,
                )
            )
            if dim not in ["all", "calendar_class", "calendar_kind"]:
                continue
            for j in np.flatnonzero(by_site[:, 0]):
                v = by_site[j : j + 1]
                individual.append(
                    dict(
                        **meta,
                        site=site_names[j],
                        dates=int((counts[:, j] > 0).sum()),
                        **summarize(v),
                    )
                )
            if dim == "all" or model != "chronos2_load":
                continue
            sub = take[day_ix]
            site_hour = np.zeros((ns, 24, len(COLS)))
            np.add.at(site_hour, site_ix[sub], hours[sub])
            for h in range(24):
                if site_hour[:, h, 0].any():
                    hourly.append(dict(**meta, local_hour=h, **summarize(site_hour[:, h])))
        print(study, model, len(actual), "observed D1 readings", flush=True)
    pairs = [p for p in CONTRASTS if set(p) <= set(models)]
    for dim, label, take in labels:
        take = np.asarray(take) & (next(iter(dates_by_model.values()))[:, :, 0].sum(axis=1) > 0)
        if take.any() and pairs:
            subset = {m: v[take] for m, v in dates_by_model.items()}
            paired.extend(compare(study, days[take], subset, pairs, dim, label))
    for name, data in [
        ("scores", scores),
        ("sites", individual),
        ("hourly", hourly),
        ("paired", paired),
    ]:
        path = dest / f"dense_{name}.csv"
        temp = path.with_suffix(".tmp")
        pd.DataFrame(data).to_csv(temp, index=False)
        temp.replace(path)
    path = dest / "dense_site_days.parquet"
    temp = path.with_suffix(".tmp.parquet")
    pd.concat(details, ignore_index=True).to_parquet(temp, index=False)
    temp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=list(FILES), default=list(FILES))
    p.add_argument("--studies", nargs="+", choices=list(DATES), default=list(DATES))
    args = p.parse_args()
    for study in args.studies:
        run(study, args.models)

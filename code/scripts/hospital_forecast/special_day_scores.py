"""Rescore archived hospital forecasts by English calendar class and distance to events.

Both cohorts use the intersection of eligible histories at all five leads and original
observations only. Each quantile forecast is scored on its archived 13-point grid.
Point-only estimates have no distributional scores. Counts refer to distinct target
dates, site-days and half-hours. Run after building the horizon and engineering archives.
"""

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from design import DATES, load, positions
from horizon_design import LEADS, TZ, at_lead
from special_day_calendar import OUTSIDE, calendar_for
from uncertainty import prob_stats

from sense_energy.analysis.special_days import KIND_ORDER

CORE = {
    "chronos2_load",
    "chronos2_calendar",
    "lgb_q_load",
    "lgb_q_calendar",
    "seasonal_sarima",
    "seasonal_ema",
    "weekly_persistence",
    "weekly_analog",
    "timestral_load",
    "t0gamma_load",
    "stack_transformed_inputs",
    "cal_emos",
}


def forecasts(out, lead):
    """Keep distinct early point estimates if separately requested medians differ."""
    folder = out / "horizons" / f"d{lead:02d}"
    files = {f.stem: f for f in sorted(folder.glob("*.npy")) if not f.stem.startswith("history_")}
    if lead == 1:
        for f in sorted((out / "distributions").glob("*.npy")):
            if f.stem in files and not np.array_equal(
                np.load(files[f.stem], mmap_mode="r"), np.load(f, mmap_mode="r")
            ):
                raise ValueError(f"Different archives for the same forecast {f.stem}")
            files[f.stem] = f
        for f in sorted(out.glob("*.npy")):
            # Scalar site-day points have dimensions (issue, slot). Other arrays
            # include e.g. surveillance availability, which is an actual model here.
            if f.stem in files:
                if np.array_equal(
                    np.load(f, mmap_mode="r"), np.load(files[f.stem], mmap_mode="r")[:, :, 6]
                ):
                    continue
                files[f.stem + "_point"] = f
            else:
                files[f.stem] = f
    engineering = out / "engineering"
    for f in sorted((engineering / f"d{lead:02d}").glob("*.npy")):
        files[f.stem] = f
    for f in sorted(engineering.glob(f"cal_d{lead:02d}_*.npy")):
        files[f.stem.replace(f"cal_d{lead:02d}_", "cal_")] = f
    missing = CORE - files.keys()
    if missing:
        raise FileNotFoundError(f"Incomplete forecast archive at lead {lead}: {sorted(missing)}")
    return files


@dataclass
class Group:
    keys: dict
    ids: np.ndarray
    js: np.ndarray
    scale: np.ndarray
    rows: int
    sites: int
    active: np.ndarray
    slots: np.ndarray | None


def make_group(keys, keep, row, test, demand_sum, n, ns, tails):
    ids = np.flatnonzero(keep & (n > 0))
    js = test.j.to_numpy()[ids]
    site_demand = np.bincount(js, weights=demand_sum[ids], minlength=ns)
    active = site_demand > 0
    return Group(
        keys,
        ids,
        js,
        site_demand,
        int(n[ids].sum()),
        len(np.unique(js)),
        active,
        np.flatnonzero(keep[row]) if tails else None,
    )


def summarize(group, totals, residual_pct):
    ids = group.ids
    n = group.rows
    record = dict(
        **group.keys,
        rows=n,
        site_days=len(ids),
        sites=group.sites,
        positive_demand_sites=int(group.active.sum()),
    )
    if n == 0:
        return record

    def normalized(values):
        by_site = np.bincount(group.js, weights=values[ids], minlength=len(group.scale))
        return (
            100 * np.mean(by_site[group.active] / group.scale[group.active])
            if group.active.any()
            else np.nan
        )

    record.update(
        site_nmae=normalized(totals["abs_error"]),
        site_bias=normalized(totals["error"]),
        mae_kwh=totals["abs_error"][ids].sum() / n,
        bias_kwh=totals["error"][ids].sum() / n,
        rmse_kwh=np.sqrt(totals["squared_error"][ids].sum() / n),
        overforecast_pct=100 * totals["over"][ids].sum() / n,
    )
    if group.slots is not None:
        p = np.quantile(residual_pct[group.slots], [0.05, 0.5, 0.95])
        record.update(signed_p05_pct=p[0], signed_p50_pct=p[1], signed_p95_pct=p[2])
    if "crps" in totals:
        record.update(site_ncrps=normalized(totals["crps"]), crps_kwh=totals["crps"][ids].sum() / n)
        for key, name, unit in [
            ("cover50", "coverage50", 100),
            ("cover80", "coverage80", 100),
            ("cover90", "coverage90", 100),
            ("below80", "below80", 100),
            ("above80", "above80", 100),
            ("width80", "width80_kwh", 1),
        ]:
            record[name] = unit * totals[key][ids].sum() / n
    return record


def groups_for(cal):
    extra = {}
    ordinary = cal.calendar_class.eq("normal")
    extra["normal_context"] = np.select(
        [cal.clean_normal, ordinary], ["clean normal", "other normal"], default=""
    )
    extra["normal_weekpart"] = np.select(
        [cal.clean_normal & ~cal.weekend, cal.clean_normal & cal.weekend],
        ["clean normal weekday", "clean normal weekend"],
        default="",
    )
    prox = [
        "1 day before",
        "2–3 days before",
        "1 day after",
        "2–3 days after",
        "equidistant",
        OUTSIDE,
    ]
    categories = {
        "calendar_class": ["special", "proximity", "normal"],
        "calendar_kind": [*KIND_ORDER, "ordinary day"],
        "calendar_name": pd.unique(cal.calendar_name[cal.calendar_class.eq("special")]),
        "proximity_band": ["special", *prox],
        "strike_band": ["event", *prox],
        "heatwave_band": ["event", *prox],
        "cold_spell_band": ["event", *prox],
        "normal_context": ["clean normal", "other normal"],
        "normal_weekpart": ["clean normal weekday", "clean normal weekend"],
    }
    for key, levels in categories.items():
        labels = extra[key] if key in extra else cal[key]
        for label in levels:
            if label:
                keep = labels == label
                if key == "calendar_name":
                    keep &= cal.calendar_class.eq("special")
                yield key, label, keep


def run(study):
    out, k, a = load(study)
    test = k[k.split.eq("test")].reset_index(drop=True)
    t, valid = positions(test)
    raw = a["y"][t, test.j.to_numpy()[:, None]]
    eligible = np.logical_and.reduce([at_lead(test, a, h).eligible.to_numpy() for h in LEADS])
    mask = valid & eligible[:, None] & np.isfinite(raw)
    row = np.where(mask)[0]
    y = raw[mask].astype("float64")
    ns = a["y"].shape[1]
    n = np.bincount(row, minlength=len(test))
    demand_sum = np.bincount(row, weights=y, minlength=len(test))
    labels = calendar_for(study)
    if labels.day.duplicated().any():
        raise ValueError("Calendar must provide exactly one row per local target date.")
    cal = labels.set_index("day").loc[test.day].reset_index()
    all_dates = labels.day.to_numpy()
    day = test.day.to_numpy()
    seen = np.unique(day[n > 0])
    clock = (
        pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert(TZ).tz_localize(None).normalize()
    )
    trained = (clock >= DATES[study][0]) & (clock <= DATES[study][1])
    scales = np.nanmean(a["y"][trained], axis=0, dtype="float64")[test.j.to_numpy()[row]]
    if not (scales > 0).all():
        raise ValueError("Training site mean must be positive for residual quantiles.")
    subsets = []
    for scope, active in [
        ("all observed dates", np.ones(len(test), bool)),
        ("regular schedule", test.scheduled.to_numpy()),
    ]:
        # Generate groups from the complete calendar, including zero support.
        for dim, label, days_on_calendar in [
            ("all", "all", np.ones(len(labels), bool)),
            *groups_for(labels),
        ]:
            eligible_days = all_dates[days_on_calendar]
            keep = active & np.isin(day, eligible_days)
            scored = np.unique(day[keep & (n > 0)])
            keys = dict(
                study=study,
                scope=scope,
                dimension=dim,
                group=label,
                dates=len(scored),
                calendar_dates=len(eligible_days),
                blocks14=len(
                    np.unique((scored - np.datetime64(DATES[study][4])) // np.timedelta64(14, "D"))
                ),
            )
            subsets.append(make_group(keys, keep, row, test, demand_sum, n, ns, True))
    daysets = [
        make_group(
            dict(day=pd.Timestamp(dt), scheduled=bool(test.scheduled[day == dt].iloc[0])),
            day == dt,
            row,
            test,
            demand_sum,
            n,
            ns,
            False,
        )
        for dt in seen
    ]
    scores = []
    daily = []
    records = []
    inventory = []
    for h in LEADS:
        for model, f in forecasts(out, h).items():
            arr = np.load(f, mmap_mode="r")
            if arr.shape not in [mask.shape, (*mask.shape, 13)]:
                raise ValueError((model, arr.shape, mask.shape))
            pred = arr[mask]
            if not np.isfinite(pred).all():
                raise ValueError(f"Missing prediction on fixed support in {f}")
            distribution = arr.ndim == 3
            if distribution:
                point = pred[:, 6]
                pr = prob_stats(pred, y)
                metrics = {
                    key: pr[name]
                    for key, name in [
                        ("crps", "crps"),
                        ("cover50", "coverage50"),
                        ("cover80", "coverage80"),
                        ("cover90", "coverage90"),
                        ("below80", "below80"),
                        ("above80", "above80"),
                        ("width80", "width80"),
                    ]
                }
            else:
                point = pred
                metrics = {}
            e = point - y
            residual_pct = 100 * e / scales
            metrics.update(error=e, abs_error=abs(e), squared_error=e**2, over=e > 0)
            sums = {
                key: np.bincount(row, weights=val, minlength=len(test))
                for key, val in metrics.items()
            }
            kind = "archived quantiles" if distribution else "point only"
            keys = dict(study=study, lead=h, model=model, forecast_kind=kind)
            scores.extend({**keys, **summarize(g, sums, residual_pct)} for g in subsets)
            daily.extend({**keys, **summarize(g, sums, residual_pct)} for g in daysets)
            inventory.append({**keys, "file": str(f.relative_to(out))})
            if model in CORE:
                events = test.loc[n > 0, ["day", "site", "scheduled"]].reset_index(drop=True)
                for key in ["calendar_class", "calendar_kind", "proximity_band", "clean_normal"]:
                    events[key] = cal.loc[n > 0, key].to_numpy()
                events = events.assign(
                    **keys,
                    rows=n[n > 0],
                    actual_sum=demand_sum[n > 0],
                    **{key + "_sum": v[n > 0] for key, v in sums.items()},
                )
                records.append(events)
        print(study, h, "scored", flush=True)
    dest = out / "special_days"
    dest.mkdir(exist_ok=True)
    for name, data in [("scores", scores), ("day_scores", daily), ("inventory", inventory)]:
        path = dest / (name + ".csv")
        temp = path.with_suffix(".tmp")
        pd.DataFrame(data).to_csv(temp, index=False)
        temp.replace(path)
    path = dest / "site_days.parquet"
    temp = path.with_suffix(".tmp.parquet")
    pd.concat(records, ignore_index=True).to_parquet(temp, index=False)
    temp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", choices=list(DATES), nargs="+", default=list(DATES))
    for study in p.parse_args().studies:
        run(study)

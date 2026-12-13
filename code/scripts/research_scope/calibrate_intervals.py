"""Test known-ahead rare-day calibration of stored Chronos-2 prediction intervals.

From the repository root:
    .venv/bin/python code/scripts/research_scope/calibrate_intervals.py --output-dir /tmp/rare-cal

Uses local whole-record forecasts, meter observations and the IFS archive. Outputs
aggregate tables only. All thresholds and offsets are fitted by 30 December 2024.
No post-cutoff observations are used in the fixed calibration methods. Online
tracking and the corresponding-holiday comparator use only feedback available at issue.
"""

import argparse
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sense_energy.analysis import forecast_range as fr
from sense_energy.analysis import special_days as sd
from sense_energy.config import INTERIM_DIR, PROCESSED_DIR, REPORTS_DIR

CUTOFF = pd.Timestamp("2025-01-01")
BINS = 6  # four-hour blocks, fixed in advance
GROUPS = ("ordinary", "forecast cold", "forecast hot", "bank holiday")


def eligible_cube(forecast_path=None):
    """Use stored eligibility; drop clock-change days and require matching finite values."""
    rows = pd.read_parquet(
        REPORTS_DIR / "forecast_record/site_days.parquet",
        columns=["day", "site_code"],
        filters=[("model", "=", "chronos2_ifs")],
    ).drop_duplicates()
    days = pd.date_range(rows.day.min(), rows.day.max())
    sites = pd.Index(sorted(rows.site_code.unique()))
    shape = len(days), len(sites), 48
    eligible = np.zeros(shape[:2], bool)
    eligible[days.get_indexer(rows.day), sites.get_indexer(rows.site_code)] = True
    data = {key: np.full(shape, np.nan, np.float32) for key in ["y", "q10", "q50", "q90", "point"]}
    raw = pd.read_parquet(PROCESSED_DIR / "elec/site/wide_raw.parquet", columns=list(sites))
    local = raw.index.tz_convert("Europe/London")
    di = days.get_indexer(local.tz_localize(None).normalize())
    slot = np.asarray(local.hour * 2 + local.minute // 30)
    keep = di >= 0
    data["y"][di[keep], :, slot[keep]] = raw.to_numpy()[keep]
    file = pq.ParquetFile(
        forecast_path or REPORTS_DIR / "forecast_anatomy/forecasts_record_ifs.parquet"
    )
    for batch in file.iter_batches(
        batch_size=250_000, columns=["target", "site_code", "q10", "q50", "q90", "point"]
    ):
        frame = batch.to_pandas()
        ti = raw.index.get_indexer(frame.target)
        si = sites.get_indexer(frame.site_code)
        keep = (ti >= 0) & (si >= 0) & (di[ti] >= 0)
        for key in ("q10", "q50", "q90", "point"):
            data[key][di[ti[keep]], si[keep], slot[ti[keep]]] = frame[key].to_numpy()[keep]
    full_clock_day = np.bincount(di[di >= 0], minlength=len(days)) == 48
    eligible &= full_clock_day[:, None]
    for arr in data.values():
        eligible &= np.isfinite(arr).all(axis=2)
    eligible &= data["q50"].sum(axis=2) > 0
    for arr in data.values():
        arr[~eligible] = np.nan
    return days, sites, data


def forecast_temperature(days, sites):
    """D-1 00 UTC control, four valid times (00, 06, 12, 18 UTC) inside local target day."""
    result = np.full((len(days), len(sites)), np.nan)
    for month in sorted((INTERIM_DIR / "forecast_ifs_ens").glob("*.parquet")):
        frame = pq.read_table(
            month,
            columns=["run_time", "valid_time", "site_code", "t2m"],
            filters=[
                ("member", "=", 0),
                ("step_hours", "in", [24, 30, 36, 42]),
                ("site_code", "in", list(sites)),
            ],
        ).to_pandas()
        frame = frame[frame.run_time.dt.hour == 0].copy()
        frame["day"] = (
            frame.valid_time.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
        )
        assert ((frame.day - frame.run_time.dt.tz_localize(None)).dt.days == 1).all()
        means = (
            frame.groupby(["day", "site_code"], observed=True)
            .t2m.agg(["mean", "count"])
            .reset_index()
        )
        di, si = days.get_indexer(means.day), sites.get_indexer(means.site_code)
        keep = (di >= 0) & (si >= 0) & (means["count"].to_numpy() == 4)
        result[di[keep], si[keep]] = means["mean"].to_numpy()[keep] - 273.15
    return result


def groups(days, weather, train):
    class_id = np.zeros(weather.shape, int)
    lo, hi = np.nanquantile(weather[train], [0.05, 0.95], axis=0)
    class_id[weather < lo] = 1
    class_id[weather > hi] = 2
    cal = sd.special_calendar(str(days.min().date()), str(days.max().date()))
    bank = cal[cal.kind == "bank holiday"].copy()
    class_id[days.isin(bank.day)] = 3
    return class_id, bank


def fixed_offsets(lo, hi, scale, y, fit):
    """90th percentile of each signed bound error per site and four-hour block."""
    offsets = []
    present = fit.any(axis=1)
    lo, hi, scale, y, fit = (arr[present] for arr in (lo, hi, scale, y, fit))
    for score in [(lo - y) / scale, (y - hi) / scale]:
        sample = np.where(fit[:, :, None], score, np.nan)
        sample = sample.reshape(sample.shape[0], sample.shape[1], BINS, 48 // BINS)
        n_days = np.isfinite(sample[:, :, :, 0]).sum(axis=0)
        q = np.nanquantile(sample, 0.9, axis=(0, 3))
        # Keep the starting bound if fewer than five eligible calibration days.
        offset = np.repeat(np.where(n_days >= 5, q, 0), 48 // BINS, axis=1)
        offsets.append(offset)
    return offsets[0], offsets[1]


def positive_ordered(lo, hi):
    return np.maximum(0, np.minimum(lo, hi)), np.maximum(0, np.maximum(lo, hi))


def conditional_bounds(data, class_id, train, days):
    raw_lo, raw_hi, y = data["q10"], data["q90"], data["y"]
    scale = np.nanmean(data["q50"], axis=2, keepdims=True)
    scale[scale <= 0] = np.nan
    fit = np.broadcast_to(train[:, None], class_id.shape)
    a, b = fixed_offsets(raw_lo, raw_hi, scale, y, fit)
    blind = positive_ordered(raw_lo - a * scale, raw_hi + b * scale)
    lo, hi = (arr.copy() for arr in blind)
    for g in (1, 2, 3):
        m = class_id == g
        a, b = fixed_offsets(raw_lo, raw_hi, scale, y, fit & m)
        x, z = positive_ordered(raw_lo - a * scale, raw_hi + b * scale)
        lo[m], hi[m] = x[m], z[m]
    # Control the weather classes for seasonal and weekday variation on identical dates.
    calendar_lo, calendar_hi = (arr.copy() for arr in blind)
    seasons = (days.month.to_numpy() % 12) // 3
    calendar_id = seasons * 7 + days.dayofweek.to_numpy()
    for cal in np.unique(calendar_id):
        matches = (calendar_id == cal)[:, None]
        a, b = fixed_offsets(raw_lo, raw_hi, scale, y, fit & matches)
        target = matches & (class_id != 0)
        day, site = np.nonzero(target)
        x, z = positive_ordered(
            raw_lo[day, site] - a[site] * scale[day, site],
            raw_hi[day, site] + b[site] * scale[day, site],
        )
        calendar_lo[day, site], calendar_hi[day, site] = x, z
    return blind, (lo, hi), (calendar_lo, calendar_hi)


def holiday_comparator(data, days, cal):
    lo, hi = data["q10"].copy(), data["q90"].copy()
    possible = np.isfinite(data["y"][:, :, 0])
    for j in range(possible.shape[1]):
        available = set(days[possible[:, j]])
        prev = sd.corresponding_past_day(cal, available)
        for day, past in zip(cal.day, prev, strict=True):
            if day < CUTOFF or pd.isna(past) or past >= day - timedelta(days=1):
                continue
            i, k = days.get_loc(day), days.get_loc(past)
            ratio = sd.adjust(
                np.ones((1, 48)), data["y"][k, j : j + 1], data["point"][k, j : j + 1], "half-hour"
            )[0]
            lo[i, j] *= ratio
            hi[i, j] *= ratio
    return lo, hi


def daily_metrics(y, lo, hi):
    valid = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)

    def total(values):
        return np.where(valid, values, 0).sum(axis=-1, dtype=np.float64)

    lower_error, upper_error = y - lo, y - hi
    return {
        "half_hours": valid.sum(axis=-1),
        "demand": total(y),
        "below_pct": total(y < lo),
        "above_pct": total(y > hi),
        "coverage_pct": total((y >= lo) & (y <= hi)),
        "width_pct": total(hi - lo),
        "loss_pct": total(
            np.maximum(0.1 * lower_error, -0.9 * lower_error)
            + np.maximum(0.9 * upper_error, -0.1 * upper_error)
        ),
    }


def summaries(days, groups_, test, stats):
    rows, differences = [], []
    active = groups_ != 0
    masks = {"all days": test, "intervention days": test & active}
    masks.update({name: test & (groups_ == g) for g, name in enumerate(GROUPS)})
    for group, mask in masks.items():
        base = stats["raw"]
        mask = mask & (base["half_hours"] == 48)
        n = np.where(mask, base["half_hours"], 0).sum(axis=0)
        exists = n > 0
        if not exists.any():
            continue
        week = days.to_period("W-SUN")
        unique = week[mask.any(axis=1)].unique()
        codes = unique.get_indexer(week)
        week_rows = [np.flatnonzero(codes == w) for w in range(len(unique))]
        rng = np.random.default_rng(1124)
        boot = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=2000)

        def weekly(values, mask=mask, exists=exists, week_rows=week_rows):
            return np.stack(
                [np.where(mask[d], values[d], 0).sum(axis=0)[exists] for d in week_rows]
            )

        energy = weekly(base["demand"])
        count = weekly(base["half_hours"])
        energy_sum, count_sum = energy.sum(axis=0), count.sum(axis=0)
        boot_energy = boot @ energy

        def loss_ci(delta, boot=boot, boot_energy=boot_energy):
            return np.nanquantile(
                100
                * np.nanmean(
                    (boot @ delta) / np.where(boot_energy > 0, boot_energy, np.nan), axis=1
                ),
                [0.025, 0.975],
            )

        losses = {}
        for method, rec in stats.items():
            sums = {
                k: weekly(rec[k]).sum(axis=0)
                for k in ["coverage_pct", "below_pct", "above_pct", "width_pct", "loss_pct"]
            }
            rows.append(
                dict(
                    group=group,
                    method=method,
                    dates=int(mask.any(axis=1).sum()),
                    weeks=len(unique),
                    sites=int(exists.sum()),
                    site_days=int(mask.sum()),
                    half_hours=int(n.sum()),
                    **{
                        k: 100
                        * np.mean(v / (energy_sum if k in ["width_pct", "loss_pct"] else count_sum))
                        for k, v in sums.items()
                    },
                )
            )
            losses[method] = weekly(rec["loss_pct"])
        for method in ["blind", "season and weekday", "raw", "tracking", "point holiday rule"]:
            delta = losses["conditional"] - losses[method]
            lb, ub = loss_ci(delta)
            differences.append(
                dict(
                    group=group,
                    against=method,
                    loss_difference_pts=100 * np.mean(delta.sum(axis=0) / energy_sum),
                    lower=lb,
                    upper=ub,
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--forecasts", type=Path)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    days, sites, data = eligible_cube(args.forecasts)
    train = np.asarray(days <= CUTOFF - timedelta(days=2))
    test = np.broadcast_to(np.asarray(days >= CUTOFF)[:, None], (len(days), len(sites)))
    weather = forecast_temperature(days, sites)
    groups_, bank = groups(days, weather, train)
    print(
        f"Temperature coverage {np.isfinite(weather[test]).mean():.3f} held-out, "
        f"fit end {days[train][-1].date()}, held-out end {days[-1].date()}",
        flush=True,
    )
    stats = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        blind, conditional, calendar = conditional_bounds(data, groups_, train, days)
        for name, bounds in [
            ("raw", (data["q10"], data["q90"])),
            ("blind", blind),
            ("conditional", conditional),
            ("season and weekday", calendar),
            ("tracking", fr.bounds(data, fr.TRACKED)),
            ("point holiday rule", holiday_comparator(data, days, bank)),
        ]:
            stats[name] = daily_metrics(data["y"], *bounds)
        for rec in stats.values():
            np.testing.assert_array_equal(rec["half_hours"], stats["raw"]["half_hours"])
        results, contrasts = summaries(days, groups_, test, stats)
        holiday_dates = []
        for d in np.flatnonzero((test & (groups_ == 3)).any(axis=1)):
            observed = stats["raw"]["half_hours"][d] == 48
            if not observed.any():
                continue
            energy = stats["raw"]["demand"][d, observed]
            holiday_dates.append(
                {
                    "date": days[d].date(),
                    "sites": int(observed.sum()),
                    **{
                        m: float(100 * (r["loss_pct"][d, observed] / energy).mean())
                        for m, r in stats.items()
                    },
                }
            )
        pd.DataFrame(holiday_dates).to_csv(out / "holiday_dates.csv", index=False)
        eligible = np.isfinite(data["y"][:, :, 0])
        counts = []
        for sel, period in [(np.broadcast_to(train[:, None], test.shape), "train"), (test, "test")]:
            for i, name in enumerate(GROUPS):
                keep = sel & eligible & (groups_ == i)
                counts.append(
                    dict(
                        period=period,
                        group=name,
                        dates=int(keep.any(axis=1).sum()),
                        site_days=int(keep.sum()),
                        sites=int(keep.any(axis=0).sum()),
                        site_days_with_weather=int((keep & np.isfinite(weather)).sum()),
                    )
                )
        pd.DataFrame(counts).to_csv(out / "sample.csv", index=False)
    results.to_csv(out / "results.csv", index=False)
    contrasts.to_csv(out / "contrasts.csv", index=False)
    print(
        results.query("group in ['forecast hot', 'forecast cold','bank holiday']")
        .round(3)
        .to_string(index=False)
    )
    print(contrasts.query("against == 'blind'").round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""Descriptive import and visit profiles with the 00 UTC forecast issued the previous day."""

import sys

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from cohort import DATA, OUT, PANEL, ROOT, cohort

sys.path.insert(0, str(ROOT / "results/papers/clinical_forecasting/visits"))
sys.path.insert(0, str(ROOT / "code/src"))
from visits_data import ATTRIBUTION, mean, paired_days, source  # noqa: E402

from sense_energy.data.weather_daily import relative_humidity  # noqa: E402

HOUR = 3_600_000_000_000


def day_ahead(days, roster):
    """Match calendar days including BST. Interpolate states, difference cumulative fields."""
    use = (
        (ds.field("member") == 0)
        & (pc.hour(ds.field("run_time")) == 0)
        & ds.field("site_code").isin(roster.site)
    )
    table = ds.dataset(DATA / "interim/forecast_tigge_ens.parquet")
    fields = ["t2m", "d2m", "u10", "v10", "tcc", "tp", "ssr"]
    f = table.to_table(
        columns=["site_code", "run_time", "valid_time", "step_hours", *fields], filter=use
    ).to_pandas()
    f["day"] = pd.to_datetime(
        f.run_time.dt.tz_localize(None).to_numpy(dtype="datetime64[ns]") + np.timedelta64(1, "D")
    )
    f = f[f.day.isin(days) & f.step_hours.between(18, 48)].copy()
    assert not f.duplicated(["day", "site_code", "step_hours"]).any()
    assert ((f.valid_time - f.run_time) == pd.to_timedelta(f.step_hours, unit="h")).all()
    assert set(f.step_hours) == set(range(18, 49, 6))
    idx = (
        days.get_indexer(f.day),
        pd.Index(roster.site).get_indexer(f.site_code),
        (f.step_hours.to_numpy() - 18) // 6,
    )
    with np.load(PANEL / "panel.npz") as a:
        utc = a["utc"].reshape(-1, 48)
        change = a["clock_change"][::48]
    offsets = (utc - days.as_unit("ns").asi8[:, None]) / HOUR + 24
    np.testing.assert_array_equal(
        np.diff(offsets[~change]), np.ones_like(offsets[~change, :-1]) * 0.5
    )
    offsets[change] = np.arange(48) / 2 + 24
    assert offsets.min() == 23 and offsets.max() == 47.5
    qc = []

    def at_slot(key):
        cube = np.full((len(days), len(roster), 6), np.nan)
        cube[idx] = f[key].to_numpy(dtype=float)
        if key in ("tp", "ssr"):
            # Each rate is a six-hour average. Apportion by overlap with local clock day.
            change6 = np.diff(cube, axis=-1)
            # Tiny negative increments after subtraction of separately packed cumulative fields.
            # Reject larger reversals. The maxima here are defined in physical units over six hours.
            bound = 2160.0 if key == "ssr" else 0.04
            assert np.nanmin(change6) >= -bound, (key, np.nanmin(change6))
            qc.append(
                dict(
                    variable=key,
                    unit="J/m2" if key == "ssr" else "mm",
                    increments=np.isfinite(change6).sum(),
                    negative=(change6 < 0).sum(),
                    most_negative=np.nanmin(change6),
                    max_allowed_magnitude=bound,
                )
            )
            amount = np.maximum(change6, 0)
            rate = amount / (6 * 3600 if key == "ssr" else 12)
            v = np.take_along_axis(rate, ((offsets[:, None, :] - 18) // 6).astype(int), axis=2)
        else:
            steps = (offsets[:, None, :] - 18) / 6
            left = steps.astype(int)
            low = np.take_along_axis(cube, left, axis=-1)
            high = np.take_along_axis(cube, left + 1, axis=-1)
            v = low + (high - low) * (steps - left)
        v[change] = np.nan
        return v.transpose(0, 2, 1).astype("float32")

    t = at_slot("t2m") - 273.15
    with np.load(PANEL / "inputs/temperature_test_d01.npz") as data:
        check = data["past"].reshape(t.shape)
        full = np.isfinite(t)
        np.testing.assert_allclose(t[full], check[full], atol=6e-5)
    result = dict(
        temperature_c=t.mean(1),
        net_solar_kwh_m2=at_slot("ssr").mean(1) * 0.024,
        wind_ms=np.hypot(at_slot("u10"), at_slot("v10")).mean(1),
        humidity_pct=relative_humidity(t, at_slot("d2m") - 273.15).mean(1),
        precipitation_mm=at_slot("tp").sum(1),
        cloud_pct=at_slot("tcc").mean(1),
    )

    pd.DataFrame(qc).to_csv(OUT / "accumulations.csv", index=False)
    return result


def daily_context():
    days, roster, y, hol, clock = cohort()
    met = day_ahead(days, roster)
    observed = np.isfinite(y).all(1) & ~clock[:, None]
    periods = {
        "pre-test": (days >= "2023-06-01") & (days < "2025-06-01"),
        "test": days >= "2025-06-01",
        "summer 2025": (days >= "2025-06-01") & (days < "2025-09-01"),
    }
    support = []
    for group, mask in periods.items():
        valid = observed & mask[:, None]
        for name, x in met.items():
            support.append(
                dict(
                    period=group,
                    variable=name,
                    complete_import_days=valid.sum(),
                    complete_pairs=(valid & np.isfinite(x)).sum(),
                    sites=(valid & np.isfinite(x)).any(0).sum(),
                )
            )
    pd.DataFrame(support).to_csv(OUT / "linkage.csv", index=False)
    return days, roster, y, hol, clock, met


def write_activity(frame, name):
    f = pd.DataFrame(frame)
    f["attribution"] = ATTRIBUTION
    f.to_csv(OUT / name, index=False, float_format="%.8g")


def activity(days, r, y, hol, clock, met):
    d, b, cc, pair, visits = paired_days()
    counts, _, joined, unique = source()
    links = r.site.isin(unique.index)
    mask = days.year == 2024
    np.testing.assert_array_equal(days[mask], d)
    np.testing.assert_equal(b, hol[mask])
    np.testing.assert_equal(clock[mask], cc)
    imports = y[mask][:, :, links].sum(1)
    imports[cc] = np.nan
    np.testing.assert_allclose(imports, pair[:, :, 1], equal_nan=True)
    assert np.isfinite(pair[:, :, 0]).sum() == 7856
    days_in_year = (d.dayofweek < 5) & ~b
    base = mean(pair[days_in_year])
    weekend = mean(pair[d.dayofweek >= 5])
    drop = 100 * (1 - weekend / base)
    print("Weekend reductions", np.median(drop, axis=0))
    write_activity(
        [
            dict(
                year=2024,
                total_polygons=counts.shape[1],
                any_link_in_cohort=r.site.isin(joined.site_code).sum(),
                unique_in_cohort=links.sum(),
                trusts=r[links].trust.str.strip().nunique(),
                visits_only_cases=np.isfinite(visits).sum(),
                paired_days=np.isfinite(imports).sum(),
                excluding_holidays=np.isfinite(imports[~b]).sum(),
                median_visits_fall=np.median(drop[:, 0]),
                median_import_fall=np.median(drop[:, 1]),
                sites_visits_fall_more=(drop[:, 0] > drop[:, 1]).sum(),
                test_overlap=int((d >= "2025-06-01").sum()),
            )
        ],
        "activity.csv",
    )
    summaries = []
    for key in range(8):
        which = (d.dayofweek == key) & ~b if key < 7 else b
        rel = 100 * mean(pair[which]) / base
        for k, name in enumerate(["Visits", "Imports"]):
            quant = np.nanpercentile(rel[:, k], [25, 50, 75])
            summaries.append(
                dict(
                    group=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Holiday"][key],
                    metric=name,
                    lower=quant[0],
                    median=quant[1],
                    upper=quant[2],
                    sites=np.isfinite(rel[:, k]).sum(),
                    days=np.isfinite(imports[which]).sum(),
                )
            )
    write_activity(summaries, "activity_calendar.csv")
    # Illustrate the week of the spring bank holiday and the preceding full week.
    use = (d >= "2024-05-20") & (d <= "2024-06-02")
    j = np.flatnonzero(links)
    weather = {key: x[mask][use][:, j] for key, x in met.items()}
    balanced = np.isfinite(pair[use]).all(axis=(0, 2)) & np.logical_and.reduce(
        [np.isfinite(x).all(0) for x in weather.values()]
    )
    assert balanced.sum() >= 10
    # Use the same sites throughout. Normalise each site by its typical non-holiday weekday.
    example = pair[use][:, balanced, :] / base[balanced, :] * 100
    z = pd.DataFrame({"date": d[use], "holiday": b[use], "sites": int(balanced.sum())})
    for k, name in enumerate(["visits", "imports"]):
        z[[name + "_q25", name, name + "_q75"]] = np.percentile(
            example[:, :, k], [25, 50, 75], axis=1
        ).T
    for name, x in weather.items():
        z[name] = np.median(x[:, balanced], axis=1)
    write_activity(z, "activity_fortnight.csv")
    p = y[mask][use][:, :, j[balanced]] / base[None, None, balanced, 1] * 48 * 100
    np.testing.assert_allclose(p.mean(axis=1), example[:, :, 1])
    q = np.percentile(p, [25, 50, 75], axis=2).reshape(3, -1)
    pd.DataFrame(
        {
            "date": np.repeat(d[use], 48),
            "slot": np.tile(np.arange(48), 14),
            "sites": int(balanced.sum()),
            "lower": q[0],
            "median": q[1],
            "upper": q[2],
        }
    ).to_csv(OUT / "fortnight_profiles.csv", index=False, float_format="%.8g")


def calendar(days, r, y, hol, clock):
    """Use complete days, equal weighting of sites and their usual weekday profiles."""
    ok = (days >= "2023-06-01") & (days < "2025-06-01") & ~clock
    profiles = np.where(np.isfinite(y).all(1)[:, None, :], y, np.nan)
    work = ok & ~hol & (days.dayofweek < 5)
    ref = np.nanmean(profiles[work], axis=0)
    scales = ref.mean(0)
    kind = np.where(r.acute, "Acute", np.where(r.inpatient, "Other inpatient", "Other clinical"))
    rows = []
    summary = []
    for key, mask in [
        ("Weekday", work),
        ("Weekend", ok & (days.dayofweek >= 5)),
        ("Bank holiday", ok & hol),
    ]:
        typical = np.nanmean(profiles[mask], axis=0)
        for group in np.unique(kind):
            select = kind == group
            z = 100 * typical[:, select] / scales[select]
            assert np.isfinite(z).all()
            by_site = 100 * (1 - typical[16:36, select].mean(0) / ref[16:36, select].mean(0))
            summary.append(
                dict(
                    group=group,
                    calendar=key,
                    sites=int(select.sum()),
                    dates=int(mask.sum()),
                    days=int(np.isfinite(profiles[mask, 0][:, select]).sum()),
                    drop_pct=np.median(by_site),
                    lower=np.percentile(by_site, 25),
                    upper=np.percentile(by_site, 75),
                )
            )
            for slot, v in enumerate(z):
                rows.append(
                    dict(
                        group=group,
                        calendar=key,
                        slot=slot,
                        median=np.median(v),
                        lower=np.percentile(v, 25),
                        upper=np.percentile(v, 75),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "calendar_profiles.csv", index=False, float_format="%.8g")
    pd.DataFrame(summary).to_csv(OUT / "calendar_summary.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    d, r, y, h, c, m = daily_context()
    calendar(d, r, y, h, c)
    activity(d, r, y, h, c, m)

"""Align observed half-hourly imports with NESO National Demand for the profile paper.

Run locally with the existing study files. Only aggregate outputs are written.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
PANEL = ROOT / "results/experiments/hospital_forecast_v2"
NESO = ROOT / "code/data/external/neso"
OUT = ROOT / "results/experiments/clinical_review/profiles/grid"
START = "2025-06-01"
END = "2026-05-08"
TZ = "Europe/London"
HOURS = np.arange(48) * 0.5
WITHIN = (np.abs(HOURS[:, None] - HOURS) <= 1).astype(float)


def read_grid():
    daily = []
    for year in (2025, 2026):
        x = pd.read_csv(NESO / f"historic_demand_{year}.csv", parse_dates=["SETTLEMENT_DATE"])
        x = x[x.SETTLEMENT_DATE.between(START, END)].copy()
        if "FORECAST_ACTUAL_INDICATOR" in x:
            assert x.FORECAST_ACTUAL_INDICATOR.eq("A").all()
        daily.append(x[["SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "ND", "ENGLAND_WALES_DEMAND"]])
    g = pd.concat(daily, ignore_index=True)
    mid = g.SETTLEMENT_DATE.dt.tz_localize(TZ).dt.tz_convert("UTC")
    g["utc"] = mid + pd.to_timedelta((g.SETTLEMENT_PERIOD - 1) * 30, unit="min")
    expected = pd.date_range(
        START, pd.Timestamp(END) + np.timedelta64(1, "D"), tz=TZ, freq="30min", inclusive="left"
    )
    assert pd.DatetimeIndex(g.utc).equals(expected.tz_convert("UTC"))
    assert g.utc.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize().eq(g.SETTLEMENT_DATE).all()
    assert g[["ND", "ENGLAND_WALES_DEMAND"]].gt(0).all().all()
    n = g.groupby("SETTLEMENT_DATE").size()
    assert n[n.ne(48)].to_dict() == {pd.Timestamp("2025-10-26"): 50, pd.Timestamp("2026-03-29"): 46}
    return g[g.SETTLEMENT_DATE.isin(n[n.eq(48)].index)].reset_index(drop=True)


def inputs():
    grid = read_grid()
    d = pd.DatetimeIndex(grid.SETTLEMENT_DATE[::48])
    r = pd.read_csv(PANEL / "roster.csv").sort_values("j")
    np.testing.assert_array_equal(r.j, np.arange(len(r)))
    with np.load(PANEL / "panel.npz") as a:
        days = pd.DatetimeIndex(a["day"][::48])
        take = (days >= START) & (days <= END) & ~a["clock_change"][::48]
        assert days[take].equals(d)
        # Match both the UTC timestamp and the local half-hour start.
        utc = grid.utc.dt.as_unit("ns").astype("int64").to_numpy()
        local = (
            grid.utc.dt.tz_convert(TZ)
            .dt.tz_localize(None)
            .dt.as_unit("ns")
            .astype("int64")
            .to_numpy()
        )
        np.testing.assert_array_equal(a["utc"].reshape(-1, 48)[take].ravel(), utc)
        np.testing.assert_array_equal(a["wall"].reshape(-1, 48)[take].ravel(), local)
        # kWh per half-hour x 2 gives kW. Divide by 1000 to obtain average MW.
        mw = a["y"].reshape(-1, 48, len(r))[take].transpose(2, 0, 1).astype(float) / 500
    valid = np.isfinite(mw).all(-1)
    assert valid.sum() == 23553 and valid.any(0).all() and valid.any(1).all()
    return (
        d,
        r,
        mw,
        valid,
        {k: grid[k].to_numpy().reshape(-1, 48) for k in ("ND", "ENGLAND_WALES_DEMAND")},
    )


def peak_mass(x):
    ties = x == x.max(axis=1, keepdims=True)
    return ties / ties.sum(axis=1, keepdims=True)


def median_time(p):
    return HOURS[np.flatnonzero(p.cumsum() >= p.sum() * 0.5)[0]]


def masks(days):
    yield "all", np.ones(len(days), dtype=bool)
    for name, m in [
        ("summer", [6, 7, 8]),
        ("autumn", [9, 10, 11]),
        ("winter", [12, 1, 2]),
        ("spring_partial", [3, 4, 5]),
    ]:
        yield name, days.month.isin(m)


def top_mass(x, share):
    """Allocate exactly the required fraction across the pooled half-hours, splitting ties."""
    target = share * x.size
    cut = np.partition(x.ravel(), -int(np.ceil(target)))[-int(np.ceil(target))]
    above = x > cut
    equal = x == cut
    mass = above.astype(float) + (target - above.sum()) / equal.sum() * equal
    assert np.isclose(mass.sum(), target) and mass.min() >= 0 and mass.max() <= 1
    return mass


def timing(days, idx, x, national, site, compare):
    starts = peak_mass(x)
    grid = peak_mass(national)[idx]
    values = {
        "same_slot_pct": 100 * (starts * grid).sum(1),
        "within_1h_pct": 100 * ((starts @ WITHIN) * grid).sum(1),
        "earlier_over_1h_pct": 100
        * ((starts @ (HOURS[None, :] - HOURS[:, None] > 1)) * grid).sum(1),
        "hospital_at_grid_peak_pct": 100 * (x * grid).sum(1) / x.max(1),
        "grid_at_hospital_peak_pct": 100 * (national[idx] * starts).sum(1) / national[idx].max(1),
        "hospital_peak_mw": x.max(1),
        "hospital_at_grid_peak_mw": (x * grid).sum(1),
        "grid_peak_mw": national[idx].max(1),
        "hospital_08_12_pct": 100 * starts[:, 16:24].sum(1),
        "grid_16_20_pct": 100 * grid[:, 32:40].sum(1),
    }
    # Other target dates with the same calendar month and weekday, on identical national support.
    key = days.month * 10 + days.weekday
    match = (np.asarray(key)[:, None] == np.asarray(key)) & ~np.eye(len(days), dtype=bool)
    n = match.sum(1)
    marginal = (match @ peak_mass(national)) / np.maximum(n[:, None], 1)
    expected = 100 * ((starts @ WITHIN) * marginal[idx]).sum(1)
    allrows = []
    for season, mask in masks(days[idx]):
        if not mask.any():
            continue

        def weights(take):
            units = site[take]
            w = 1 / np.bincount(units)[units]
            return w / w.sum()

        w = weights(mask)
        control = mask & (n[idx] > 0)
        wc = weights(control)
        row = dict(
            period=season,
            records=int(mask.sum()),
            dates=len(np.unique(idx[mask])),
            units=len(np.unique(site[mask])),
            median_hospital_hour=median_time(w @ starts[mask]),
            median_grid_hour=median_time(w @ grid[mask]),
            **{k: w @ v[mask] for k, v in values.items()},
            matched_records=control.sum(),
            matched_within_1h_pct=wc @ values["within_1h_pct"][control],
            matched_other_date_within_1h_pct=wc @ expected[control],
        )
        assert row["same_slot_pct"] <= row["within_1h_pct"] + 1e-8
        allrows.append(dict(**compare, **row))
    return allrows


def tails(x, idx, national, site, compare):
    # Rank imports and demand over the same observed dates within each site.
    rows = []
    for k in np.unique(site):
        m = site == k
        for frac in (0.05, 0.01):
            a = top_mass(x[m], frac)
            b = top_mass(national[idx[m]], frac)
            both = (a * b).sum()
            rows.append(
                dict(
                    top_pct=frac * 100,
                    overlap_pct=100 * both / b.sum(),
                    hospital_at_top_grid_pct=100
                    * (x[m] / x[m].max(1, keepdims=True) * b).sum()
                    / b.sum(),
                    national_high_dates=int((b.sum(1) > 0).sum()),
                    overlap_dates=int(((a * b).sum(1) > 0).sum()),
                    slots=b.size,
                )
            )
    output = []
    for pct, g in pd.DataFrame(rows).groupby("top_pct"):
        output.append(
            dict(
                **compare,
                top_pct=pct,
                units=len(g),
                mean_overlap_pct=g.overlap_pct.mean(),
                median_overlap_pct=g.overlap_pct.median(),
                mean_hospital_at_top_grid_pct=g.hospital_at_top_grid_pct.mean(),
                mean_national_high_dates=g.national_high_dates.mean(),
                mean_overlap_dates=g.overlap_dates.mean(),
                slots=g.slots.sum(),
            )
        )
    return output


def assess(days, r, mw, valid, national, series):
    timing_rows = []
    high_rows = []
    coverage = []
    for name, group in [
        ("all", np.ones(len(r), bool)),
        ("acute", r.acute.to_numpy()),
        ("nonacute", ~r.acute.to_numpy()),
    ]:
        broad = group & (valid.mean(1) >= 0.98)
        common_dates = valid[broad].all(0)
        for tag in ("by_site", "daily_sum", "fixed_all_dates", "fixed_98pct", "fixed_common_dates"):
            keep = group.copy()
            if tag.startswith("fixed"):
                keep = broad if tag == "fixed_98pct" else group & valid.all(1)
            use = valid & keep[:, None]
            if tag in {"fixed_98pct", "fixed_common_dates"}:
                # The smaller cohort on these same dates isolates the change in membership.
                use[:, ~common_dates] = False
            included = use.sum(0) > 0
            daily_count = use.sum(0)[included]
            if tag.startswith("by_site"):
                site, idx = np.nonzero(use)
                x = mw[site, idx]
            else:
                idx = np.where(included)[0]
                x = np.where(use[..., None], mw, 0).sum(0)[idx]
                site = np.zeros(len(idx), int)
            assert np.isfinite(x).all() and x.min() > 0
            key = dict(series=series, group=name, design=tag)
            coverage.append(
                dict(
                    **key,
                    sites=int(keep.sum()),
                    trusts=r.trust[keep].str.strip().nunique(),
                    dates=int(included.sum()),
                    site_days=int(use.sum()),
                    min_sites=daily_count.min(),
                    median_sites=np.median(daily_count),
                    max_sites=daily_count.max(),
                    mean_prior_power_share_pct=100
                    * np.mean((r.scale_kwh.to_numpy() @ use)[included])
                    / r.scale_kwh[group].sum(),
                )
            )
            timing_rows.extend(timing(days, idx, x, national, site, key))
            if tag != "daily_sum":
                high_rows.extend(tails(x, idx, national, site, key))
    return pd.DataFrame(coverage), pd.DataFrame(timing_rows), pd.DataFrame(high_rows)


def run():
    days, roster, mw, valid, series = inputs()
    OUT.mkdir(exist_ok=True, parents=True)
    tables = [assess(days, roster, mw, valid, x, name) for name, x in series.items()]
    for name, pairs in zip(
        ("coverage", "timing", "overlap"), zip(*tables, strict=True), strict=True
    ):
        table = pd.concat(pairs, ignore_index=True)
        assert np.isfinite(table.select_dtypes(include="number").to_numpy()).all()
        table.to_csv(OUT / (name + ".csv"), index=False, float_format="%.8g")
    print(tables[0][1].query("period=='all'").round(2).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()

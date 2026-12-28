"""Descriptive import profiles around rain onset, using offline pre-test observations."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
PANEL = ROOT / "results/experiments/hospital_forecast_v2"
DATA = ROOT / "code/data/interim"
OUT = ROOT / "results/experiments/clinical_review/profiles/lags"
H = np.arange(-6, 25)
OFFSETS = np.array([-14, -7, 7, 14]) * 24
PERIODS = [(-6, -4), (-3, -1), (0, 2), (3, 5), (6, 11), (12, 23), (24, 24), (0, 23)]
WALL = pd.date_range("2023-06-01", "2025-06-01", freq="h", inclusive="left")


def load():
    r = pd.read_csv(PANEL / "roster.csv").sort_values("j")
    np.testing.assert_array_equal(r.j, np.arange(len(r)))
    with np.load(PANEL / "panel.npz") as a:
        i = pd.DatetimeIndex(a["wall"]).get_indexer(WALL)
        assert i.min() >= 0 and np.all(np.diff(i) == 2)
        assert (a["wall"][i + 1] - a["wall"][i] == 1_800_000_000_000).all()
        kwh = a["y"][i].astype(float) + a["y"][i + 1]
        ok = ~(a["holiday"][i].astype(bool) | a["clock_change"][i].astype(bool))
        utc = pd.DatetimeIndex(a["utc"][i], tz="UTC")
        assert utc[ok].tz_convert("Europe/London").tz_localize(None).equals(WALL[ok])
    w = pd.read_parquet(
        DATA / "weather_reanalysis.parquet",
        columns=["site_code", "datetime", "tp", "sf"],
        filters=[("site_code", "in", r.site.tolist()), ("member", "=", 0)],
    )
    # ERA5 precipitation is accumulated over the hour ENDING at the recorded UTC time.
    ends = utc + np.timedelta64(1, "h")

    def accumulation(key):
        tab = w.pivot(index="datetime", columns="site_code", values=key).loc[ends, r.site]
        z = tab.to_numpy(dtype=float) * 1000
        assert np.isfinite(z).all() and (z >= 0).all()
        return z

    total = accumulation("tp")
    snow = accumulation("sf")
    # Verify both UTC -> local alignment and unit conversion against separate daily data.
    dd = pd.read_parquet(
        DATA / "weather_daily.parquet", columns=["site_code", "date", "precip_mm", "snow_mm_we"]
    )
    keep = ok[::24]
    for key, x in [("precip_mm", total), ("snow_mm_we", snow)]:
        truth = dd.pivot(index="date", columns="site_code", values=key).loc[
            WALL[::24][keep], r.site
        ]
        np.testing.assert_allclose(
            x.reshape(-1, 24, len(r)).sum(1)[keep], truth, rtol=1e-6, atol=1e-6
        )
    offset = (WALL - utc.tz_localize(None)).total_seconds().to_numpy() / 3600
    scale = np.nanmean(kwh[ok], axis=0)
    assert (scale > 0).all()
    return r, 100 * kwh / scale, ok, offset, total, np.maximum(total - snow, 0)


def matches(y, ok, offset, total, rain):
    # All wet and dry windows use all 31 hours, including onset+24.
    ix = np.arange(6, len(WALL) - 24)
    ix = ix[ok[ix[:, None] + H].all(1)]
    events = []
    for j in range(y.shape[1]):
        p = total[:, j]
        x = rain[:, j]
        f = y[:, j]
        candidates = ix[x[ix] >= 0.1]
        candidates = candidates[(p[candidates[:, None] + H[:6]] < 0.1).all(1)]
        amount = x[candidates[:, None] + np.arange(3)].sum(1)
        # Keep the first qualifying episode so successive wet profiles cannot overlap.
        last = -len(H)
        for t, mm in zip(candidates, amount, strict=True):
            if mm < 1 or t - last < len(H):
                continue
            last = t
            if not np.isfinite(f[t + H]).all():
                continue
            m = t + OFFSETS
            m = m[(m >= 6) & (m < len(WALL) - 24)]
            m = m[offset[m] == offset[t]]
            items = m[:, None] + H
            dry = (p[items] < 0.1).all(1) & (p[items].sum(1) < 1)
            use = dry & ok[items].all(1) & np.isfinite(f[items]).all(1)
            if not use.any():
                continue
            controls = m[use]
            assert ((controls - t) % (7 * 24) == 0).all() and (
                offset[items[use]] == offset[t]
            ).all()
            delta = f[t + H] - f[items[use]].mean(0)
            events.append((j, t, mm, len(controls), controls.min() < t < controls.max(), *delta))
    return pd.DataFrame(events, columns=["j", "onset", "rain", "controls", "bracket", *H])


def summarise(events, roster):
    # Estimate each site's mean first. Preserve common weather shocks across sites
    # by clustering the centered contributions by month of episode onset.
    monthly = WALL[events.onset.to_numpy()].to_period("M")
    dates = WALL[events.onset.to_numpy()].normalize()
    counts = events.groupby("j").size()
    a = events[H].to_numpy()
    pre = a[:, :6].mean(1, keepdims=True)
    windows = np.column_stack([a[:, (lo <= H) & (hi >= H)].mean(1) for lo, hi in PERIODS])
    both = np.column_stack([a, windows])
    adjusted = both - pre
    site = events.j.to_numpy()
    trust = roster.trust.str.strip().to_numpy()[site]
    site_w = 1 / (len(counts) * counts.loc[site].to_numpy())
    assert np.isclose(site_w.sum(), 1)
    raw = site_w @ both
    mean = site_w @ adjusted
    np.testing.assert_allclose(mean, raw - raw[:6].mean(), atol=1e-10)
    np.testing.assert_allclose(mean[-1], mean[6:30].mean(), atol=1e-10)
    np.testing.assert_allclose(
        mean, pd.DataFrame(adjusted).groupby(site).mean().mean(0), atol=1e-10
    )
    local = pd.DataFrame(adjusted).groupby(site).transform("mean").to_numpy()
    scores = pd.DataFrame((adjusted - local) * site_w[:, None]).groupby(monthly).sum().to_numpy()
    n = len(scores)
    err = np.sqrt(n / (n - 1) * np.square(scores).sum(0)) * student.ppf(0.975, n - 1)
    omit = []
    for omit_trust in np.unique(trust):
        use = trust != omit_trust
        omit.append(site_w[use] @ adjusted[use] / site_w[use].sum())
    support = dict(
        sites=len(counts),
        trusts=len(omit),
        events=len(events),
        unique_dates=dates.nunique(),
        months=n,
        median_events_per_site=counts.median(),
        min_events_per_site=counts.min(),
        mean_controls=events.controls.mean(),
        bracketed=events.bracket.sum(),
        median_3h_mm=events.rain.median(),
        pre_gap=(site_w @ pre)[0],
    )
    rows = []
    for i, (lo, hi) in enumerate([(h, h) for h in H] + PERIODS):
        rows.append(
            dict(
                kind="hour" if i < len(H) else "window",
                start=lo,
                end_inclusive=hi,
                wet_minus_dry=raw[i],
                change=mean[i],
                lower=mean[i] - err[i],
                upper=mean[i] + err[i],
                omit_trust_min=np.min(omit, axis=0)[i],
                omit_trust_max=np.max(omit, axis=0)[i],
            )
        )
    return support, rows


def run():
    r, *data = load()
    e = matches(*data)
    assert not e.duplicated(["j", "onset"]).any() and np.isfinite(e[H]).all().all()
    assert e.groupby("j").onset.diff().dropna().min() >= len(H)
    supports, profiles = [], []
    for name, group in [("all", e), ("acute", e[r.acute.to_numpy()[e.j]])]:
        for label, sub in [
            ("at_least_1mm", group),
            ("at_least_3mm", group[group.rain >= 3]),
            ("bracketed_1mm", group[group.bracket]),
        ]:
            key = dict(group=name, design=label)
            support, shape = summarise(sub, r)
            supports.append(dict(**key, **support))
            profiles.extend([dict(**key, **row) for row in shape])
    OUT.mkdir(exist_ok=True, parents=True)
    for tag, rows in [("coverage", supports), ("profiles", profiles)]:
        df = pd.DataFrame(rows)
        assert np.isfinite(df.select_dtypes("number")).all().all()
        df.to_csv(OUT / f"hourly_{tag}.csv", index=False, float_format="%.8g")
    print(pd.DataFrame(supports).round(2).to_string(index=False))
    print(
        df.query("kind=='window' and (design=='at_least_1mm' or (start==0))")
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()

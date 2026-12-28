"""Retrospective associations of rain, snow and humidity with day-ahead forecast errors.

Run with repository Python. Reads frozen Chronos-3 Large meter-only predictions and
ERA5 daily aggregates. Does not fit a forecasting model or overwrite forecasts.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
PANEL = ROOT / "results/experiments/hospital_forecast_v2"
DAILY = ROOT / "code/data/interim/weather_daily.parquet"
OUT = ROOT / "results/experiments/clinical_review/profiles/lags"
MODEL = "large_c32768_none"
LAGS = range(4)
EVENT = {"rain_mm": 10.0, "snow_mm_we": 1.0, "rh_mean": 90.0}
UNIT = {"rain_mm": 10.0, "snow_mm_we": 1.0, "rh_mean": 10.0}


def panel():
    r = pd.read_csv(PANEL / "roster.csv").set_index("j", verify_integrity=True)
    cases = pd.read_parquet(PANEL / "cases/d01.parquet")
    cases = cases[cases.split.eq("test") & cases.eligible].reset_index(drop=True)
    q = np.load(PANEL / "forecasts/d01" / (MODEL + ".npy"), mmap_mode="r")
    assert q.shape == (len(cases), 48, 13)
    # Index before subsetting cases. The archive follows the full eligible test order.
    use = cases.observed.eq(48) & ~cases.clock_change
    c = cases[use].copy()
    median = q[use.to_numpy(), :, 6].astype(float)
    slots = c["first"].to_numpy()[:, None] + np.arange(48)
    with np.load(PANEL / "panel.npz") as a:
        y = a["y"][slots, c.j.to_numpy()[:, None]].astype(float)
        np.testing.assert_array_equal(
            a["day"][slots[:, 0]].astype("datetime64[ns]"), c.day.to_numpy()
        )
    assert np.isfinite(y).all() and np.isfinite(median).all()
    meta = r.loc[c.j].set_axis(c.index)
    assert c.site.eq(meta.site).all()
    assert c.issue.eq(c.day - np.timedelta64(450, "m")).all()
    c["error"] = 100 * (y - median).mean(1) / meta.scale_kwh.to_numpy()
    c["trust"] = meta.trust
    c["acute"] = meta.acute
    c["block"] = (c.day - pd.Timestamp("2025-06-01")).dt.days // 14
    values = ["t_mean", "rh_mean", "solar_kwh_m2", "wind_mean", "precip_mm", "snow_mm_we"]
    weather = pd.read_parquet(DAILY, columns=["site_code", "date", "n_hours", *values])
    weather = weather[weather.site_code.isin(c.site)].set_index(
        ["site_code", "date"], verify_integrity=True
    )
    for lag in LAGS:
        day = c.day - np.timedelta64(lag, "D")
        aligned = weather.reindex(pd.MultiIndex.from_arrays([c.site, day])).set_axis(c.index)
        hours = (
            day.add(np.timedelta64(1, "D")).dt.tz_localize("Europe/London")
            - day.dt.tz_localize("Europe/London")
        ).dt.total_seconds() / 3600
        assert aligned.n_hours.eq(hours).all()
        assert np.isfinite(aligned[values].to_numpy()).all()
        rain = aligned.precip_mm.astype(float) - aligned.snow_mm_we
        assert rain.min() > -0.01
        aligned["rain_mm"] = rain.clip(lower=0)
        c = c.join(aligned.add_suffix(f"_{lag}"))
    assert not c.duplicated(["day", "j"]).any()
    return c.reset_index(drop=True)


def controls(c):
    # Project out an independent monthly level, weekly pattern, holiday effect,
    # and piecewise-linear current temperature response in each site.
    t = c.t_mean_0.to_numpy()
    local = np.column_stack(
        [
            pd.get_dummies(c.day.dt.to_period("M"), dtype=float),
            pd.get_dummies(c.weekday, drop_first=True, dtype=float),
            c.holiday,
            t,
            *[np.maximum(0, t - cut) for cut in (5, 15.5, 20)],
        ]
    )
    common = []
    for lag in LAGS:
        common.extend([c[f"solar_kwh_m2_{lag}"], c[f"wind_mean_{lag}"]])
        if lag:
            tt = c[f"t_mean_{lag}"]
            common.extend([tt, *[np.maximum(0, tt - cut) for cut in (5, 15.5, 20)]])
    return local, np.column_stack(common)


def site_gram(yx, z, indices):
    a = yx[indices]
    x = z[indices]
    # Least squares absorbs site-specific calendar and temperature terms,
    # including a separate month intercept for each site.
    residual = a - x @ np.linalg.lstsq(x, a, rcond=1e-10)[0]
    return residual.T @ residual / len(a)


def coefficients(g, cols, n):
    gram = g[np.ix_(cols, cols)]
    design = gram[1:, 1:]
    return np.linalg.solve(design, gram[1:, 0])[:n]


def fits(c):
    local, common = controls(c)
    keys = [(k, lag) for k in EVENT for lag in LAGS]
    cols = [c[f"{k}_{lag}"].to_numpy(float) for k, lag in keys]
    events = np.column_stack([v >= EVENT[k] for (k, _), v in zip(keys, cols, strict=True)])
    continuous = np.column_stack([v / UNIT[k] for (k, _), v in zip(keys, cols, strict=True)])
    n = len(keys)
    yx = np.column_stack([c.error, events, continuous, common])
    common_cols = np.arange(1 + 2 * n, yx.shape[1])
    designs = {
        k: np.r_[0, np.arange(1 + i * n, 1 + (i + 1) * n), common_cols]
        for i, k in enumerate(("indicator", "continuous"))
    }

    def both(g):
        return np.stack([coefficients(g, idx, n) for idx in designs.values()])

    groups = c.groupby("j").indices
    sites = list(groups.values())
    trusts = np.array([c.trust.iloc[idx[0]] for idx in sites])
    blocks = c.block.to_numpy()
    gram = np.stack([site_gram(yx, local, idx) for idx in sites])
    full = both(gram.mean(0))
    minus_trust = np.stack([both(gram[trusts != t].mean(0)) for t in np.unique(trusts)])
    delete = []
    for b in np.unique(blocks):
        gs = []
        for idx, g in zip(sites, gram, strict=True):
            take = idx[blocks[idx] != b]
            assert len(take) > 0
            gs.append(g if len(take) == len(idx) else site_gram(yx, local, take))
        delete.append(both(np.mean(gs, axis=0)))
    minus_block = np.stack(delete)
    return keys, events, designs, full, minus_trust, minus_block


def results(c, group):
    keys, events, designs, full, minus_trust, minus_block = fits(c)
    stats = []
    contrasts = []
    for j, (k, lag) in enumerate(keys):
        exposed = c[events[:, j]]
        others = c[~events[:, j]]
        cases = exposed.groupby("j").error.mean()
        baseline = others.groupby("j").error.mean().reindex(cases.index)
        assert np.isfinite(baseline).all()
        info = dict(group=group, variable=k, lag_days=lag)
        stats.append(
            dict(
                **info,
                threshold=EVENT[k],
                records=len(c),
                sites=c.j.nunique(),
                mean_error=c.groupby("j").error.mean().mean(),
                exposed_records=len(exposed),
                exposed_sites=exposed.j.nunique(),
                exposed_dates=exposed.day.nunique(),
                exposed_blocks=exposed.block.nunique(),
                exposed_trusts=exposed.trust.nunique(),
                event_error=cases.mean(),
                other_error=baseline.mean(),
                raw_difference=(cases - baseline).mean(),
                positive_site_contrasts=(cases > baseline).sum(),
            )
        )
        for i, design in enumerate(designs):
            t = minus_trust[:, i, j]
            b = minus_block[:, i, j]
            contrasts.append(
                dict(
                    **info,
                    design=design,
                    increment=EVENT[k] if design == "indicator" else UNIT[k],
                    coefficient=full[i, j],
                    trust_min=t.min(),
                    trust_max=t.max(),
                    block_min=b.min(),
                    block_max=b.max(),
                )
            )
    return stats, contrasts


def run():
    data = panel()
    events = []
    slopes = []
    for group, frame in [("all", data), ("acute", data[data.acute])]:
        a, b = results(frame.reset_index(drop=True), group)
        events.extend(a)
        slopes.extend(b)
    OUT.mkdir(exist_ok=True, parents=True)
    for key, rows in [("events", events), ("adjusted", slopes)]:
        table = pd.DataFrame(rows)
        assert table.notna().all().all()
        table.to_csv(OUT / f"residuals_{key}.csv", index=False, float_format="%.8g")
    print(pd.DataFrame(slopes).query("design=='indicator'").round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()

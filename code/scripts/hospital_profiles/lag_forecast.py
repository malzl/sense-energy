"""Issue-safe distributed weather lag additions to a frozen day-ahead forecaster."""

from functools import partial

import numpy as np
import pandas as pd
from cohort import OUT, PANEL, cohort
from common import load_cases
from linked import day_ahead
from numba import njit
from score import crps13
from snow import weather_runs
from threadpoolctl import threadpool_limits

from sense_energy.data.weather_daily import relative_humidity

DEST = OUT / "lags"
ARM = "large_c32768_temp"
BANDS = 4


def features(d, r):
    runs = pd.date_range("2024-05-24", "2026-05-07")
    raw = weather_runs(runs, r, qc_path=None)
    rain = np.maximum(raw["tp"] - raw["sf"], 0)
    rh = relative_humidity(raw["t2m"], raw["d2m"])
    # Forecast-day local totals including first hour of summer time days,
    # for separately issued forecasts. BST days start at +23h, GMT at +24h.
    target = runs + pd.offsets.Day(1)
    a = target.tz_localize("Europe/London").tz_convert("UTC").tz_localize(None)
    b = (
        (target + pd.offsets.Day(1))
        .tz_localize("Europe/London")
        .tz_convert("UTC")
        .tz_localize(None)
    )
    lo = ((a - runs) / np.timedelta64(1, "h")).to_numpy()
    hi = ((b - runs) / np.timedelta64(1, "h")).to_numpy()
    edges = np.arange(0, 49, 6)
    weight = (np.minimum(hi[:, None], edges) - np.maximum(lo[:, None], edges - 6)).clip(0, 6) / 6
    np.testing.assert_allclose(weight.sum(1) * 6, hi - lo)

    def total(x):
        return np.sum(x * weight[:, None, :], axis=2)

    def state(x):
        mid = 0.5 * (x[:, :, 1:] + x[:, :, :-1])
        return (mid * weight[:, None, 1:]).sum(-1) / weight.sum(1)[:, None]

    wet = total(rain)
    snow = total(raw["sf"])
    humid = state(rh)
    temp = state(raw["t2m"])
    w = day_ahead(d, r)

    # Interpolate just six missing clock-change days for lags of nuisance fields,
    # using the last available prior forecast. No backward filling.
    def control(key):
        x = w[key][d.get_indexer(target)]
        idx = np.maximum.accumulate(np.where(np.isfinite(x), np.arange(len(x))[:, None], 0), axis=0)
        return x[idx, np.arange(len(r))]

    idx = d.get_indexer(target)
    assert (idx >= 0).all()
    z = total(raw["tp"])
    ok = np.isfinite(w["precipitation_mm"][idx])
    np.testing.assert_allclose(z[ok], w["precipitation_mm"][idx][ok], atol=2e-5)
    short = {}

    # Windows ending 12 UTC on issue date. Use the first 24 h of each archived
    # run, up to 12 UTC for the present run. No verifying observations used.
    def past(x):
        return np.concatenate([np.roll(x, 1, axis=0)[:, :, 3:5], x[:, :, 1:3]], axis=2)

    rain24 = past(rain)
    snow24 = past(raw["sf"])
    humid24 = past((rh + np.roll(rh, 1, axis=2)) * 0.5)
    short.update(
        rain6=np.log1p(rain24[:, :, -1]),
        rain24=np.log1p(rain24.sum(-1)),
        burst=rain24.max(-1),
        wet_duration=(rain24 >= 1).sum(-1),
        snow24=np.log1p(snow24.sum(-1)),
        humid24=humid24.mean(-1),
        humid_duration=(humid24 >= 90).sum(-1),
        humid_change=humid24[:, :, -1] - humid24[:, :, 0],
    )
    return target, dict(
        t=temp,
        solar=control("net_solar_kwh_m2"),
        wind=control("wind_ms"),
        cloud=control("cloud_pct"),
        rain=wet,
        snow=snow,
        rh=humid,
        **short,
    )


def prepare(c, dates, w, r):
    i = dates.get_indexer(c.day)
    j = c.j.to_numpy()
    assert i.min() >= 4 and (c.day - pd.offsets.Day(1) == c.issue.dt.normalize()).all()

    def get(x, lag=0):
        return w[x][i - lag, j]

    dayangle = 2 * np.pi * c.day.dt.dayofyear.to_numpy() / 365.25
    t = get("t")
    base = [
        np.sin(dayangle),
        np.cos(dayangle),
        t,
        np.maximum(t - 18, 0),
        np.maximum(15.5 - t, 0),
        get("solar"),
        get("wind"),
        get("cloud"),
        get("t", 1),
        get("t", 2),
        get("t", 3),
        c.holiday.to_numpy(float),
        (c.weekday >= 5).to_numpy(float),
    ]
    today = [get(k) for k in ("rain", "snow", "rh")]

    def engineered(lag):
        a, b, h = [get(x, lag) for x in ["rain", "snow", "rh"]]
        return dict(rain=[np.log1p(a), a >= 10], snow=[np.log1p(b), b >= 1], rh=[h, h >= 90])

    x = engineered(0)
    transformed = [*x["rain"], *x["snow"], *x["rh"]]
    groups = {k: sum([engineered(lag)[k] for lag in (1, 2, 3)], []) for k in x}
    short = [
        get(k)
        for k in (
            "rain6",
            "rain24",
            "burst",
            "wet_duration",
            "snow24",
            "humid24",
            "humid_duration",
            "humid_change",
        )
    ]
    arms = {
        "controls": base,
        "raw": base + today,
        "transformed": base + transformed,
        **{k + "_lags": base + transformed + v for k, v in groups.items()},
        "all_lags": base + transformed + sum(groups.values(), []),
        "short": base + transformed + short,
        "combined": base + transformed + sum(groups.values(), []) + short,
    }
    return {k: np.column_stack(v) for k, v in arms.items()}, dict(
        all=np.ones(len(c), bool),
        acute=r.acute.to_numpy()[j],
        rain_today=get("rain") >= 10,
        rain_prior=get("rain", 1) >= 10,
        snow_prior=get("snow", 1) >= 1,
        humid_prior=get("rh", 1) >= 90,
    )


def fit(x, y):
    # Robust location correction in units of forecast spread. Fixed L2 penalty,
    # no hyperparameter search on the historical test scores.
    train = np.isfinite(y)
    mu = x[train].mean(0)
    sd = x[train].std(0)
    design = np.column_stack([np.ones(len(x)), np.clip((x - mu) / np.maximum(sd, 1e-6), -6, 6)])
    a = design[train]
    b = y[train]
    p = np.eye(a.shape[1]) * (len(a) * 0.1)
    p[0, 0] = 0
    beta = np.zeros(a.shape[1])
    for _ in range(7):
        wt = np.minimum(1, 0.5 / np.maximum(np.abs(b - a @ beta), 1e-8))
        beta = np.linalg.solve((a.T * wt) @ a + p, a.T @ (b * wt))
    return design @ beta


def bootstrap(loss, c, weights):
    # Shared 14-day exponential multiplier weights retain every site on rare days.
    site = c.j.to_numpy()
    block = (c.day - c.day.min()).dt.days.to_numpy() // 14

    def sums(v):
        return np.bincount(site * 25 + block, v, minlength=77 * 25).reshape(77, 25)

    totals = sums(weights)
    good = totals.sum(1) > 0
    x = sums(loss)[good]
    n = totals[good]
    rng = np.random.default_rng(413)
    draw = rng.exponential(1, (1999, 25))
    sample = (x @ draw.T / (n @ draw.T)).mean(0)
    return np.percentile(sample, [2.5, 97.5])


def native(test, selected):
    archive = OUT.parent / "revision/private"
    np.testing.assert_array_equal(
        np.load(archive / "keys.npy"), test[["j", "first", "last"]].to_numpy()
    )
    qa = np.full((len(test), 48, 103), np.nan, dtype=np.float32)
    present = np.zeros(len(test), bool)
    for k in ("clinical_slots", "partial0", "partial1"):
        with np.load(archive / f"{k}.npz") as f:
            i = f["ids"]
            assert not present[i].any()
            present[i] = True
            qa[i] = f["q"]
            if k == "clinical_slots":
                levels = f["levels"]
            np.testing.assert_array_equal(f["levels"], levels)
    np.testing.assert_array_equal(np.flatnonzero(present), selected.index)
    assert levels[11] == 0.1 and levels[51] == 0.5 and levels[-12] == 0.9
    return qa[present], levels


@njit
def score_shift(y, quant, levels, offset, factor):
    # Integrate the affine quantile function exactly, including its constant tails.
    mid = len(levels) // 2
    assert quant.shape[2] == len(levels) and levels[mid] == 0.5
    assert y.shape == offset.shape and y.shape == factor.shape
    assert y.shape[1] == quant.shape[1] and y.shape[0] == quant.shape[0]
    values = np.zeros(y.shape, dtype=np.float64)
    for i in range(y.shape[0]):
        for j in range(y.shape[1]):
            obs = y[i, j]
            if not np.isfinite(obs):
                continue
            val = obs * 0.5
            m = float(quant[i, j, mid])
            lo = 0.0
            a = max(0.0, m + offset[i, j] + factor[i, j] * (quant[i, j, 0] - m))
            for k in range(len(levels) + 1):
                hi = levels[k] if k < len(levels) else 1.0
                b = max(
                    0.0,
                    m + offset[i, j] + factor[i, j] * (quant[i, j, min(k, len(levels) - 1)] - m),
                )
                rise = b - a
                width = hi - lo
                pos = (
                    (a + b) * 0.5 - obs
                    if a >= obs
                    else (0.0 if b <= obs else (b - obs) ** 2 / (2 * rise))
                )
                val += width * (pos - a * (lo + width * 0.5) - rise * (lo * 0.5 + width / 3))
                lo = hi
                a = b
            values[i, j] = max(2 * val, 0.0)
    return values


def rate(loss, ids, mask, denom, represented):
    return np.bincount(ids, weights=loss * mask, minlength=77)[represented] / denom[represented]


def get_losses(observed, scale, forecasts, levels, predictions):
    losses = {}
    valid = np.isfinite(observed)
    for arm, (delta, factor) in predictions.items():
        low, median, high = [forecasts[:, :, i].astype(float) for i in [11, 51, -12]]
        lo = np.maximum(median + delta + factor * (low - median), 0)
        hi = np.maximum(median + delta + factor * (high - median), 0)
        centre = np.maximum(median + delta, 0)
        crps = score_shift(observed, forecasts, levels, delta, factor)
        check = np.maximum(
            0,
            (median + delta)[:4, :, None]
            + factor[:4, :, None] * (forecasts[:4] - median[:4, :, None]),
        )
        mask = valid[:4]
        np.testing.assert_allclose(
            crps[:4][mask], crps13(observed[:4][mask], check[mask], levels), atol=1e-8
        )
        ae = np.where(valid, np.abs(observed - centre), 0)
        cover = (observed >= lo) & (observed <= hi)
        losses[arm] = dict(
            crps=(100 * crps / scale).sum(1),
            mae=(100 * ae / scale).sum(1),
            coverage=100 * cover.sum(1),
            width=(100 * (hi - lo) * valid / scale).sum(1),
        )
    return losses


def corrections(arms, q, yi, n, dispersion):
    med = q[:, :, 6].astype(float)
    spread = np.maximum(q[:, :, -2] - q[:, :, 1], 0.05 * np.maximum(med, 0.01))
    error = ((yi - med) / spread).reshape(len(q), BANDS, 12)
    target = error.mean(-1)
    target[n:] = np.nan
    predictions = {"frozen": (np.zeros_like(yi[n:]), np.ones_like(yi[n:]))}
    for key, x in arms.items():
        assert np.isfinite(x).all()
        est = np.column_stack([fit(x, b) for b in target.T])
        delta = np.repeat(est[n:], 12, axis=1) * spread[n:]
        factor = np.ones_like(delta)
        if dispersion:
            # Relative spread. Estimate the average absolute error within each band,
            # normalised by the typical training value in that band.
            width = np.abs(error - est[:, :, None]).mean(-1)
            width[n:] = np.nan
            w = np.column_stack([fit(x, b) for b in width.T])
            factor = np.repeat(np.clip(w[n:] / w[:n].mean(0), 0.6, 1.6), 12, axis=1)
        predictions[key] = (delta, factor)
    return predictions


def dataset():
    d, r, y, h, cc = cohort()
    dates, w = features(d, r)
    fitcases = pd.read_parquet(PANEL / "inputs/confirm.parquet").reset_index(drop=True)
    test = load_cases(1)
    test = test[test.split.eq("test") & test.eligible].reset_index(drop=True)
    blocks = []
    quant = []
    for k, c in [("confirm_d01", fitcases), ("d01", test)]:
        use = (~c.clock_change) & (c.observed > 0)
        if k == "confirm_d01":
            use &= c.day < "2025-05-31"
        q = np.load(PANEL / "forecasts" / k / (ARM + ".npy"), mmap_mode="r")
        assert len(q) == len(c)
        quant.append(q[use])
        blocks.append(c[use].copy())
    c = pd.concat(blocks, ignore_index=True)
    n = len(blocks[0])
    assert c.day.iloc[:n].max() < c.issue.iloc[n:].min().normalize()
    q = np.concatenate(quant)
    j = c.j.to_numpy()
    yi = y[d.get_indexer(c.day), :, j]
    assert np.isfinite(yi[n:]).sum() == 1199016
    arms, groups = prepare(c, dates, w, r)
    forecasts, levels = native(test, blocks[1])
    q[n:] = forecasts[:, :, [6, 11, 21, 26, 31, 41, 51, 61, 71, 76, 81, 91, 96]]
    scale = r.scale_kwh.to_numpy()[j[n:], None]
    return c, n, yi, arms, groups, forecasts, levels, q, scale


def report(te, groups, losses, valid, refs):
    rows = []
    for group, mask in groups.items():
        counts = valid.sum(1) * mask
        ids = te.j.to_numpy()
        denom = np.bincount(ids, weights=counts, minlength=77)
        represented = denom > 0

        weighted = partial(rate, ids=ids, mask=mask, denom=denom, represented=represented)
        if not represented.any():
            continue
        for arm, loss in losses.items():
            ref = refs.get(arm, "transformed")
            diff = (loss["crps"] - losses[ref]["crps"]) * mask
            low, high = (
                bootstrap(diff, te, counts) if te.day[mask].nunique() >= 30 else (np.nan, np.nan)
            )
            improvement = weighted(diff)
            rows.append(
                dict(
                    group=group,
                    arm=arm,
                    reference=ref,
                    sites=represented.sum(),
                    dates=te.day[mask].nunique(),
                    cases=mask.sum(),
                    slots=counts.sum(),
                    **{k: weighted(v).mean() for k, v in loss.items()},
                    delta=improvement.mean(),
                    lower=low,
                    upper=high,
                    sites_improved=(improvement < 0).sum(),
                )
            )
    return pd.DataFrame(rows)


def calculate():
    c, n, yi, arms, groups, forecasts, levels, q, scale = dataset()
    te = c.iloc[n:].reset_index(drop=True)
    refs = dict(frozen="frozen", controls="frozen", raw="controls", transformed="raw")
    for dispersion, filename in [(False, "forecast"), (True, "forecast_spread")]:
        predictions = corrections(arms, q, yi, n, dispersion)
        losses = get_losses(yi[n:], scale, forecasts, levels, predictions)
        result = report(
            te, {k: v[n:] for k, v in groups.items()}, losses, np.isfinite(yi[n:]), refs
        )
        result.to_csv(DEST / f"{filename}.csv", index=False, float_format="%.9g")
        print("Pretest and test cases", n, len(te))
        print(result.loc[result.group == "all"].round(5).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        calculate()

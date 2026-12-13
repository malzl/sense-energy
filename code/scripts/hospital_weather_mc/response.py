# ruff: noqa: E402
# Configure the numerical libraries or the path to the study code before imports.
"""Estimate nonlinear responses to verifying temperatures on pre-test v2 calendar forecasts.
Outputs are in pretest site units. Keep the calendar quantiles as archived, never refit Chronos.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/hospital_weather_mc"
V2 = OUT.parent / "hospital_forecast_v2"
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
from common import LEVELS as LEVELS
from score import crps13 as crps13

TEST = pd.Timestamp("2025-06-01")
VALID = pd.Timestamp("2024-12-01")
STOP = pd.Timestamp("2025-05-25")
G = np.r_[np.repeat(np.arange(4), 12), 4]
DAY = pd.date_range("2023-06-01", "2026-05-08")


# Four six-hour means, and the 48 interpolated half-hours at a local day. Exclude clock changes.
def clockweights(bst):
    t = (np.arange(48) / 2 + 24 - int(bst) - 18) / 6
    m = np.maximum(1 - np.abs(t[:, None] - np.arange(6)), 0)
    assert np.allclose(m.sum(1), 1)
    return m


WH = np.stack([clockweights(b) for b in [0, 1]])
W = WH.reshape(2, 4, 12, 6).mean(2)


def cases():
    early = pd.read_parquet(V2 / "inputs/confirm.parquet")
    late = pd.read_parquet(V2 / "cases/d01.parquet").query("eligible and split=='test'")
    frame = pd.concat([early, late], ignore_index=True)
    assert frame.eligible.all() and not frame.duplicated(["j", "day"]).any()
    assert pd.to_datetime(frame.day).dt.normalize().equals(frame.day)
    q = np.concatenate(
        [np.load(V2 / "forecasts" / k / "large_c32768_flag.npy") for k in ("confirm_d01", "d01")]
    )
    assert len(frame) == len(q)
    r = pd.read_csv(V2 / "roster.csv").sort_values("j")
    assert np.array_equal(frame.site, r.site.to_numpy()[frame.j])
    assert (frame.issue == frame.day - pd.Timedelta(hours=7, minutes=30)).all()
    # Frozen scale only for reporting. Use Jun 2023-May 2024 imports for the response regression.
    scale = r.scale_kwh.to_numpy()
    with np.load(V2 / "panel.npz") as z:
        y = z["y"].astype(float)
        d = pd.to_datetime(z["day"])
        assert (d[frame["first"]] == frame.day.to_numpy()).all()
        before = (d >= DAY[0]) & (d < pd.Timestamp("2024-06-01"))
        base = np.nanmean(y[before], axis=0)
        assert np.all(base > 0)
    idx = frame["first"].to_numpy()[:, None] + np.arange(48)
    j = frame.j.to_numpy()
    y = y[idx, j[:, None]]
    assert np.array_equal(np.isfinite(y).sum(1), frame.observed)
    with np.load(V2 / "inputs/temperature_cases_d01.npz") as z:
        past = z["past"]
        idxpast = frame["last"].to_numpy()[:, None] + np.arange(-335, 1)
        pre = past[idxpast, j[:, None]].mean(1, dtype=float)
    grid = DAY.get_indexer(frame.day)
    assert grid.min() >= 0 and np.isfinite(pre).all()
    bst = (
        pd.DatetimeIndex(frame.day).tz_localize("Europe/London").tz_convert("UTC").hour == 23
    ).astype(int)
    eligible = (~frame.clock_change & (frame.observed > 0)).to_numpy()
    test = frame.day.ge(TEST).to_numpy() & eligible
    assert np.isfinite(y[test]).sum() == 1199016
    return frame, q, scale, base, y, pre, grid, bst, eligible


def tempfeatures(z):
    """z: four six-hour means. Five regressions, one per period plus the maximum."""
    m = z.mean(-1)
    c = np.maximum(15.5 - z, 0)
    h = np.maximum(z - 18, 0)
    daily = np.stack([m, c.mean(-1), h.mean(-1), c.max(-1), h.max(-1)], -1)
    local = np.concatenate([z, m[..., None]], -1)
    return (
        np.concatenate(
            [
                np.broadcast_to(daily[..., None, :], (*local.shape, 5)),
                local[..., None],
                np.maximum(15.5 - local, 0)[..., None],
                np.maximum(local - 18, 0)[..., None],
            ],
            -1,
        )
        / 5
    )


def fit(x, y):
    # Regression of departures from the median. Ridge on fixed physical scales + Huber weights.
    n = len(x)
    assert n >= 28 and np.isfinite(x).all()
    keep = np.ones(n)
    for _ in range(4):
        pen = np.eye(x.shape[1]) * 9
        pen[0, 0] = 1e-8
        w = keep[:, None] * x
        b = np.linalg.solve(w.T @ x + pen, w.T @ y)
        err = y - x @ b
        keep = np.minimum(1, max(0.04, 2 * np.median(np.abs(err))) / np.maximum(1e-8, np.abs(err)))
    return b


def build():
    frame, q, scale, base, y, pre, grid, bst, eligible = cases()
    j = frame.j.to_numpy()
    with np.load(OUT / "inputs/base.npz") as f:
        assert np.array_equal(f["day"], DAY) and np.array_equal(f["j"], np.arange(77))
        verifying = f["truth"][grid, j]
    temp = np.einsum("ijk,ik->ij", W[bst], verifying.astype(float))
    feat = tempfeatures(temp)
    assert np.isfinite(feat[eligible]).all()
    true = np.column_stack([y, np.max(y, axis=1)]) / base[j, None]
    q = q.astype(float) / base[j, None, None]
    med = np.column_stack([q[:, :, 6], q[:, :, 6].max(1)])
    k = np.argmax(q[:, :, 6], 1)
    sd = (q[:, :, 11] - q[:, :, 1]) / 2.563103131
    spread = np.clip(np.column_stack([sd, sd[np.arange(len(k)), k]]), 0.04, 1.0)
    # Same ex ante covariates in all comparisons. Intercept + temperature of past week
    # from archived issued controls, with heating & cooling terms.
    static = np.stack(
        [np.ones(len(pre)), pre / 5, np.maximum(15.5 - pre, 0) / 5, np.maximum(pre - 18, 0) / 5], 1
    )
    x = np.concatenate([np.broadcast_to(static[:, None, :], (len(j), 5, 4)), feat], -1)
    resid = true - med
    # Daily mean residual of each six-hour period is a single response, so every day gets one weight.
    n = np.isfinite(resid[:, :48]).reshape(-1, 4, 12).sum(-1)
    periods = np.nansum(resid[:, :48].reshape(-1, 4, 12), 2) / np.maximum(n, 1)
    yy = np.column_stack([np.where(n >= 8, periods, np.nan), resid[:, 48]])
    yy[~eligible] = np.nan
    active = eligible & ((frame.day.between(VALID, STOP) | frame.day.ge(TEST)).to_numpy())
    out = np.full((len(frame), 5, x.shape[-1]), np.nan)
    records = []
    # Validation forecasts from sequential 28-day fits, frozen at test start. Seven-day weather lag.
    windows = list(pd.date_range(VALID, STOP, freq="28D")) + [TEST]
    for first, last in zip(windows, windows[1:] + [DAY[-1] + pd.Timedelta(days=1)], strict=True):
        train = (frame.day <= (first - pd.Timedelta(days=7))).to_numpy()
        take = active & (frame.day >= first).to_numpy() & (frame.day < last).to_numpy()
        fits = []
        for site in range(77):
            for g in range(5):
                idx = train & (j == site) & np.isfinite(yy[:, g])
                fits.append(int(idx.sum()))
                out[take & (j == site), g] = fit(x[idx, g], yy[idx, g])
        records.append(
            dict(
                from_day=str(first.date()),
                last_input=str(frame.day[train].max().date()),
                cases=int(take.sum()),
                min_train=min(fits),
                median_train=np.median(fits),
            )
        )
    assert np.isfinite(out[active]).all()
    pd.DataFrame(records).to_csv(OUT / "windows.csv", index=False)
    correction = np.einsum("ngk,nk->ng", out[active, :, :4], static[active])
    np.savez(
        OUT / "response.npz",
        j=j[active],
        grid=grid[active],
        bst=bst[active],
        truth=true[active],
        spread=spread[active],
        offset=med[active] + correction[:, G],
        coeff=out[active, :, 4:],
        conversion=100 * base[j[active]] / scale[j[active]],
        test=frame.day.ge(TEST).to_numpy()[active],
        row=np.where(active)[0],
        baseline=q[active, :, :],
        temp=temp[active],
    )
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    build()

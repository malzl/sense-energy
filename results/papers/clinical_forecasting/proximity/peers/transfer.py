"""One-day pooled ridge forecasts using only pre-issue meter readings from other sites.

Run from repository root with .venv/bin/python -B. Only aggregate comparisons are written.
"""

# ruff: noqa: E402 -- thread limits must be set before scientific imports.
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
if hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:3])

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path("code/scripts/hospital_forecast_v2").resolve()))
from common import DATA, LEVELS, OUT, load_panel
from score import Panel, crps13, test_cases

HERE = Path(__file__).resolve().parent
TRAIN = pd.Timestamp("2023-06-01")
TEST = pd.Timestamp("2025-06-01")
N_CAL = 28
WARM = 84
BANDS = [(0, 12), (12, 20), (20, 28), (28, 33)]
SPECS = {
    "local": (),
    "mean": ("mean",),
    "geographic": ("geographic",),
    "covariance": ("covariance",),
    "both": ("geographic", "covariance"),
    "mean_geographic": ("mean", "geographic"),
    "mean_covariance": ("mean", "covariance"),
    "external": ("geo_external", "cov_external"),
}


def locations(r):
    g = pd.read_parquet(
        DATA / "geo/sites_geo.parquet", columns=["site_code", "eastings", "northings"]
    )
    xy = g.set_index("site_code", verify_integrity=True).loc[r.site].to_numpy(float)
    assert np.isfinite(xy).all() and r.trust.notna().all()
    dist = cdist(xy, xy) / 1000
    tr = r.trust.to_numpy()
    return dist, (dist > 0) & (tr[:, None] != tr[None, :])


def arrays(a, r):
    day = pd.DatetimeIndex(a["day"][::48])
    assert np.all(np.diff(day.asi8) == 86400 * 10**9)

    def cube(v):
        return v.reshape(-1, 48, len(r)).transpose(0, 2, 1).astype(float)

    y, h = cube(a["y"]), cube(a["hist"])
    # The v2 "past" array gives each day's 48 issued forecasts from the preceding 00 UTC run.
    with np.load(OUT / "inputs/temperature_test_d01.npz") as f:
        t = cube(f["past"])
        assert f["complete"].all() and np.isfinite(t).all()
        assert np.allclose(t[day.get_indexer(f["day"]), f["j"]], f["future"][:, -48:])
    clock = a["clock_change"][::48].astype(bool)
    holiday = a["holiday"][::48].astype(bool)
    week = day.weekday.to_numpy()
    c = np.vstack((np.zeros(len(r), int), np.cumsum(np.isfinite(a["y"]), 0)))
    # Exclusive end of input for forecast of day d is 16:30 on d-1.
    end = np.arange(len(day)) * 48 - 15
    end = np.maximum(336, end)
    eligible = (c[end] - c[end - 336] >= 269) & (c[end] > c[end - 48])
    return day, y, h, t, clock, holiday, week, eligible


def anomaly(y, h, clock):
    # Four same-weekday references, computed strictly before each date.
    ref = np.zeros_like(y)
    ref[28:] = np.median(np.stack([h[28 - k : -k] for k in (7, 14, 21, 28)]), axis=0)
    denom = np.maximum(0.01, ref.mean(2))
    dev = (y - ref) / denom[:, :, None]
    dev[:28] = np.nan
    dev[clock] = np.nan
    dev[ref.mean(2) <= 0.01] = np.nan
    # Use a band only if all its original meter readings are present.
    z = np.stack([np.clip(dev[:, :, i:j].mean(-1), -1, 1) for i, j in BANDS], axis=1)
    return ref, z


def condition(covariance, allowed):
    """For each target, forecast its standardised anomaly from permitted donors."""
    n = len(allowed)
    w = np.zeros_like(covariance)
    for i in range(n):
        ix = np.flatnonzero(allowed[i])
        w[i, ix] = solve(covariance[np.ix_(ix, ix)], covariance[ix, i], assume_a="pos")
    assert not np.diag(w).any() and not np.any(w[~allowed])
    return w


def signals(z, ix, ntrain, dist, external):
    """Kriging and conditional covariance predictions at issue. No outcome of day d used.

    Seasonal anomalies with unavailable input are replaced by the estimated mean anomaly
    (zero on the standardised scale). Standardisation and covariance are estimated before
    each 28-day training fold. Both freeze at the first test origin.
    """
    ns = len(dist)
    u = np.sqrt(3) * dist / 60
    spatial = (1 + u) * np.exp(-u) + 0.35 * np.eye(ns)
    others = ~np.eye(ns, dtype=bool)
    geo = condition(spatial, others)
    geo_x = condition(spatial, external)
    names = ("own", "mean", "geographic", "covariance", "geo_external", "cov_external")
    arrays = {k: np.empty((len(ix), ns, len(BANDS))) for k in names}
    # Work backwards from test onset so all calibration fold boundaries match the feature folds.
    boundaries = [0] + sorted(range(ntrain, 0, -28)) + [len(ix)]
    for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
        # Last day in this fit is the calendar day before the first issue.
        prior = z[28 : ix[start] - 1]
        assert len(prior) >= 60
        mu = np.nanmean(prior, axis=0)
        sd = np.maximum(0.03, np.nanstd(prior, axis=0))
        mu, sd = np.nan_to_num(mu), np.nan_to_num(sd, nan=0.2)
        standard = np.nan_to_num((prior - mu) / sd).clip(-4, 4)
        matrix = standard.reshape(-1, ns)
        cv = matrix.T @ matrix / len(matrix)
        cv = 0.65 * cv + 0.35 * np.eye(ns)
        h = slice(start, stop)
        now = z[ix[h] - 1]
        vals = np.nan_to_num((now - mu) / sd).clip(-4, 4)
        for k, w in (
            ("geographic", geo),
            ("geo_external", geo_x),
            ("covariance", condition(cv, others)),
            ("cov_external", condition(cv, external)),
        ):
            arrays[k][h] = (vals @ w.T).transpose(0, 2, 1)
        arrays["own"][h] = vals.transpose(0, 2, 1)
        total = vals.sum(-1, keepdims=True) - vals
        valid = np.isfinite(now).astype(float)
        count = valid.sum(-1, keepdims=True) - valid
        arrays["mean"][h] = (total / np.maximum(count, 1)).transpose(0, 2, 1)
    return arrays


def design(ix, h, t, ref, holiday, week, dates, own):
    # Weekly mean at issue is the scale for daily forecasts and errors.
    end = 48 * ix - 15
    hist = h.transpose(0, 2, 1).reshape(-1, h.shape[1])
    cs = np.vstack((np.zeros(h.shape[1]), np.cumsum(hist, axis=0)))
    scale = np.maximum(0.01, (cs[end] - cs[end - 336]) / 336)
    base = np.clip(ref[ix] / scale[..., None], 0, 4)
    d = ix - 1

    def norm(a):
        return np.clip(a / scale[..., None], 0, 4)

    a = norm(h[d, :, :33])
    b = norm(h[d - 1])
    old = norm(h[ix - 7])
    # Clock, calendar, seasonal and forecast temperature covariates.
    recent = np.stack([h[d - j].mean(2) for j in range(1, 8)], axis=2)
    recent = norm(recent)
    wk = week[d[:, None] - np.arange(1, 8)]
    contrast = (recent * (wk[:, None, :] < 5)).sum(2) / 5 - (recent * (wk[:, None, :] >= 5)).sum(
        2
    ) / 2
    phi = 2 * np.pi * dates[ix].dayofyear.to_numpy() / 365.25
    cal = np.column_stack(
        (
            np.eye(7)[week[ix]],
            holiday[ix],
            holiday[d],
            week[d] >= 5,
            holiday[ix - 7],
            np.sin(phi),
            np.cos(phi),
        )
    )
    cal = np.broadcast_to(cal[:, None, :], scale.shape + (cal.shape[1],))
    temps = t[ix].reshape(*scale.shape, 4, 12).mean(3)
    prior = np.stack([t[ix - j].mean(2) for j in range(1, 8)], axis=2)
    change = temps.mean(2) - prior.mean(2)
    cov = np.stack(
        (
            temps.mean(2),
            np.maximum(temps.mean(2) - 18, 0),
            np.maximum(12 - temps.mean(2), 0),
            change,
            change * contrast,
            np.abs(change),
            contrast,
            prior[:, :, 0],
        ),
        axis=-1,
    )
    blocks = [a, b, old, base, recent, own, cal, cal[:, :, :10] * contrast[..., None], temps, cov]
    return np.concatenate(blocks, axis=-1), scale, base


def forecast(x, target, usable, ntrain):
    """Expand every four weeks in pre-test calibration, freeze predictions after May."""
    out = np.empty((len(x) - ntrain + WARM, x.shape[1], 48))
    steps = list(range(ntrain - WARM, ntrain + 1, 28)) + [len(x)]
    for left, right in zip(steps[:-1], steps[1:], strict=True):
        # First target has issue on left-1. Last training target is left-2.
        good = usable[: left - 1]
        xx = x[: left - 1][good]
        yy = target[: left - 1][good]
        mean, sd = xx.mean(0), xx.std(0).clip(0.01)
        xx -= mean
        xx /= sd
        center = yy.mean(0)
        reg = 0.003 * len(xx)
        beta = solve(xx.T @ xx + reg * np.eye(xx.shape[1]), xx.T @ (yy - center), assume_a="pos")
        dest = slice(left - (ntrain - WARM), right - (ntrain - WARM))
        out[dest] = ((x[left:right] - mean) / sd) @ beta + center
    return out


def evaluate(pred, scale, raw, base, valid, panel, d, j, ntrain):
    # Errors for the first 84 dates come from rolling forecasts on strictly earlier data.
    start = ntrain - WARM
    raw, scale, base, valid = raw[start:], scale[start:], base[start:], valid[start:]
    point = np.maximum(0, base + pred)
    errors = raw / scale[..., None] - point
    # For each test case take the latest 28 earlier completed and fully observed eligible days.
    # Fall back to the pooled pre-test rolling errors if fewer than 14 days are available.
    fallback = np.quantile(errors[: WARM - 1][valid[: WARM - 1]], LEVELS, axis=0).T
    q = np.empty((len(j), 48, len(LEVELS)))
    n_fallback = 0
    for site in np.unique(j):
        rows = np.flatnonzero(j == site)
        history = np.flatnonzero(valid[:, site])
        stop = np.searchsorted(history, d[rows] - start - 1)
        rank = stop[:, None] - np.arange(1, N_CAL + 1)
        idx = history[rank.clip(0)]
        sample = errors[idx, site].copy()
        sample[rank < 0] = np.nan
        enough = stop >= N_CAL
        delta = np.empty((len(rows), 48, len(LEVELS)))
        delta[enough] = np.quantile(sample[enough], LEVELS, axis=1).transpose(1, 2, 0)
        limited = (stop >= 14) & ~enough
        if limited.any():
            delta[limited] = np.nanquantile(sample[limited], LEVELS, axis=1).transpose(1, 2, 0)
        delta[stop < 14] = fallback
        n_fallback += int((stop < 14).sum())
        q[rows] = np.maximum(
            0,
            (point[d[rows] - start, site, :, None] + delta)
            * scale[d[rows] - start, site, None, None],
        )
    assert np.isfinite(q).all() and np.all(np.diff(q, axis=-1) >= 0)
    return crps13(panel.y, q[panel.mask]), n_fallback


def main():
    a, r = load_panel()
    r = r.sort_values("j")
    assert np.array_equal(r.j, np.arange(77)) and r.site.is_unique
    day, y, h, t, clock, holiday, week, eligible = arrays(a, r)
    ref, z = anomaly(y, h, clock)
    ix = np.flatnonzero(day >= TRAIN)
    ntrain = int(np.sum(day[ix] < TEST))
    assert day[ix[ntrain - 2]] == pd.Timestamp("2025-05-30")
    cases = test_cases(1)
    panel = Panel(cases, a, r, block_days=14)
    d = day[ix].get_indexer(cases.day)
    j = cases.j.to_numpy()
    assert d.min() == ntrain and eligible[ix[d], j].all()
    assert np.array_equal(ix[d] * 48 - 16, cases["last"])
    assert len(panel.y) == 1199016
    features = signals(z, ix, ntrain, *locations(r))
    x, scale, base = design(ix, h, t, ref, holiday, week, day, features["own"])
    raw = y[ix]
    usable = eligible[ix] & np.isfinite(raw).all(2) & ~clock[ix, None]
    target = np.clip(raw / scale[..., None], 0, 4) - base
    print("Training cases, test slots", int(usable[: ntrain - 1].sum()), len(panel.y), flush=True)
    scores, losses = {}, {}
    for name, additions in SPECS.items():
        design_mat = np.concatenate([x] + [features[a] for a in additions], axis=-1)
        pred = forecast(design_mat, target, usable, ntrain)
        loss, n_fallback = evaluate(pred, scale, raw, base, usable, panel, d, j, ntrain)
        scores[name] = panel.scaled(loss)
        losses[name] = loss
        print(name, scores[name], "pooled fallback cases", n_fallback, flush=True)
    rows = []
    contrasts = [(name, "local") for name in SPECS if name != "local"]
    contrasts.extend(
        [
            ("mean_geographic", "mean"),
            ("mean_covariance", "mean"),
            ("both", "geographic"),
            ("both", "covariance"),
            ("external", "both"),
        ]
    )
    for name, baseline in contrasts:
        ci = panel.paired(losses[name], losses[baseline], draws=3999, seed=413)
        assert ci["draws"] == 3999
        rows.append(
            dict(
                reference=baseline,
                model=name,
                reference_crps=scores[baseline],
                crps=scores[name],
                slots=len(panel.y),
                **ci,
            )
        )
    result = pd.DataFrame(rows)
    print(result.round(5).to_string(index=False), flush=True)
    result.to_csv(HERE / "comparison.csv", index=False)


if __name__ == "__main__":
    main()

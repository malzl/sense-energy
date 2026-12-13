"""Reference rules and the seasonal ARIMA on the v2 cases (CPU, seconds per lead).

    nice -n 19 .venv/bin/python code/scripts/hospital_forecast_v2/references.py

Point rules (all from readings available at the issue):
* last_reading: the latest original reading at or before the issue;
* climatology: site mean of original training readings by weekday and slot (training period);
* weekly_persistence: the latest homologous slot (same weekday and slot) that ended by the issue;
* weekly_analogue: exponentially weighted mean of the 8 latest homologous slots, half-life chosen
  on validation (0.5, 1, 2, 4 or 8 weeks) by site-scaled MAE;
* sarima: (1,0,0)(0,1,0)_m by conditional least squares on training readings, m = 48 or 336 chosen
  on validation.
Distributions: validation residual quantiles in units of the issue-time weekly mean level, by
6-hour clock band, per site when it has 64 or more residuals, else pooled (as the archive).
"""

import json

import numpy as np
import pandas as pd
from common import DAYS, LEADS, LEVELS, MEDIAN, OUT, load_cases, load_panel, save_forecast

HALF_LIVES = (0.5, 1, 2, 4, 8)


def split(c, name):
    if name == "test":
        return c[c.split.eq("test") & c.eligible].reset_index(drop=True)
    return c[c.split.eq(name) & c.eligible & c.usable].reset_index(drop=True)


def targets(c):
    return c["first"].to_numpy()[:, None] + np.arange(48)


def level(c, a):
    rows = c["last"].to_numpy()[:, None] + np.arange(-335, 1)
    return np.maximum(a["hist"][rows, c.j.to_numpy()[:, None]].mean(axis=1), 0.1)


def homologous(c, k):
    """Index of the k-th latest (k=0 newest) same-weekday slot that ended by the issue."""
    t = targets(c)
    last = c["last"].to_numpy()[:, None]
    newest = t - ((t - last + 335) // 336) * 336
    return newest - 336 * k


def last_reading(c, a):
    ok = np.isfinite(a["y"])
    idx = np.where(ok, np.arange(len(ok))[:, None], -1)
    latest = np.maximum.accumulate(idx, axis=0)
    pos = latest[c["last"].to_numpy(), c.j.to_numpy()]
    return np.repeat(a["y"][pos, c.j.to_numpy()][:, None], 48, axis=1)


def climatology_table(a):
    day = pd.to_datetime(a["day"])
    train = np.asarray((day >= DAYS["train"][0]) & (day <= DAYS["train"][1]))
    key = a["weekday"].astype(int) * 48 + a["slot"].astype(int)
    out = np.full((336, a["y"].shape[1]), np.nan)
    for j in range(a["y"].shape[1]):
        v = a["y"][train, j]
        k = key[train]
        ok = np.isfinite(v)
        s = np.bincount(k[ok], weights=v[ok], minlength=336)
        n = np.bincount(k[ok], minlength=336)
        out[:, j] = s / np.maximum(n, 1)
    return out, key


def climatology(c, a, table):
    tab, key = table
    return tab[key[targets(c)], c.j.to_numpy()[:, None]]


def analogue(c, a, half_life):
    j = c.j.to_numpy()[:, None]
    if half_life is None:
        return a["hist"][homologous(c, 0), j]
    w = 2.0 ** (-np.arange(8) / half_life)
    w /= w.sum()
    return sum(w[k] * a["hist"][homologous(c, k), j] for k in range(8))


def sarima_phi(a, period):
    day = pd.to_datetime(a["day"])
    train = np.asarray((day >= DAYS["train"][0]) & (day <= DAYS["train"][1]))
    y = a["y"][train].astype("float64")
    d = y[period:] - y[:-period]
    xx, yy = d[:-1], d[1:]
    ok = np.isfinite(xx) & np.isfinite(yy)
    den = np.where(ok, xx**2, 0).sum(axis=0)
    return np.clip(np.where(ok, xx * yy, 0).sum(axis=0) / np.maximum(den, 1e-8), -0.99, 0.99)


def sarima(c, a, period, phi):
    j = c.j.to_numpy()
    last = c["last"].to_numpy()
    h = int((c["first"] + 48 - c["last"] - 1).max())
    pred = np.empty((len(c), h))
    delta = a["hist"][last, j] - a["hist"][last - period, j]
    for step in range(1, h + 1):
        base = a["hist"][last + step - period, j] if step <= period else pred[:, step - period - 1]
        pred[:, step - 1] = base + delta * phi[j] ** step
    return np.maximum(np.take_along_axis(pred, targets(c) - last[:, None] - 1, axis=1), 0)


def site_nmae(p, c, a):
    y = a["y"][targets(c), c.j.to_numpy()[:, None]]
    ok = np.isfinite(y)
    e = pd.Series(np.where(ok, np.abs(p - y), 0).sum(1)).groupby(c.j.to_numpy()).sum()
    d = pd.Series(np.where(ok, y, 0).sum(1)).groupby(c.j.to_numpy()).sum()
    return float((e / d.replace(0, np.nan)).mean() * 100)


def intervals(val, test, a, pv, pt):
    """Validation residual quantiles by clock band (per site if >= 64 residuals, else pooled)."""
    yv = a["y"][targets(val), val.j.to_numpy()[:, None]]
    r = (yv - pv) / level(val, a)[:, None]
    ok = np.isfinite(r)
    band_v = np.broadcast_to(np.arange(48) // 12, r.shape)
    jv = np.broadcast_to(val.j.to_numpy()[:, None], r.shape)
    band_t = np.broadcast_to(np.arange(48) // 12, pt.shape)
    jt = test.j.to_numpy()
    shift = np.zeros((*pt.shape, len(LEVELS)), "float32")
    for b in range(4):
        pooled = np.quantile(r[ok & (band_v == b)], LEVELS)
        for j in np.unique(jt):
            local = r[ok & (band_v == b) & (jv == j)]
            q = np.quantile(local, LEVELS) if len(local) >= 64 else pooled
            sel = (jt[:, None] == j) & (band_t == b)
            shift[sel] = q - q[MEDIAN]
    return pt[:, :, None] + shift * level(test, a)[:, None, None]


def main():
    a, roster = load_panel()
    table = climatology_table(a)
    phis = {p: sarima_phi(a, p) for p in (48, 336)}
    log = {}
    for lead in LEADS:
        c = load_cases(lead)
        val, test = split(c, "validation"), split(c, "test")
        rules = {
            "last_reading": lambda f: last_reading(f, a),
            "climatology": lambda f: climatology(f, a, table),
            "weekly_persistence": lambda f: analogue(f, a, None),
        }
        for name, rule in rules.items():
            save_forecast(name, lead, intervals(val, test, a, rule(val), rule(test)))
        scores = {h: site_nmae(analogue(val, a, h), val, a) for h in HALF_LIVES}
        best = min(scores, key=scores.get)
        save_forecast(
            "weekly_analogue",
            lead,
            intervals(val, test, a, analogue(val, a, best), analogue(test, a, best)),
        )
        ss = {p: site_nmae(sarima(val, a, p, phis[p]), val, a) for p in phis}
        period = min(ss, key=ss.get)
        save_forecast(
            "sarima",
            lead,
            intervals(
                val,
                test,
                a,
                sarima(val, a, period, phis[period]),
                sarima(test, a, period, phis[period]),
            ),
        )
        log[f"d{lead:02d}"] = {
            "analogue_half_life": best,
            "analogue_validation": scores,
            "sarima_period": period,
            "sarima_validation": ss,
            "validation_cases": len(val),
            "test_cases": len(test),
        }
        print(lead, log[f"d{lead:02d}"], flush=True)
    (OUT / "references.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()

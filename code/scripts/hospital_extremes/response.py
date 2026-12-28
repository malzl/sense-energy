"""Do the forecasts react to temperature as much as the demand of the hospitals did? Test period.

1. Slope test. The same regression is applied to measured and to forecast demand: change per deg C of the
   forecast temperature above 16 and below 12 deg C, compared within site, month and type of day.
2. Exchange test. The forecast temperature is replaced by the realised temperature. The forecast should then
   move towards the measured demand. A slope of 1 between the remaining error and this movement means that the
   size of the reaction is correct, below 1 that it is too large, above 1 that it is too small.
3. Changed temperature. The reaction to -8, -4, +4 and +8 deg C, next to the reaction expected from past days.
Everything is computed for each of the seven lead days. Intervals resample fortnights of issues.
"""

import sys

import numpy as np
import pandas as pd
from scenario_base import GROUPS, HOME, PRIVATE, RAM, panel
from weather_inputs import variant

MODELS = ["regression", "lightgbm", "timexer", "chronos2", "base", "large"]
DRAWS = 1000


def windows(a, field):
    """Mean of a [run, site, step] weather field over each of the seven 24-hour windows of every issue."""
    out = np.empty((len(a["anchors"]), 77, 7), "f")
    for i, b in enumerate(a["anchors"]):
        run = a["runs"][b]
        step = a["slotutc"][b] - 48 * run + np.arange(336)
        lo, hi, w = step // 12, (step + 11) // 12, (step % 12) / 12
        z = field[run]
        x = z[:, lo] * (1 - w) + z[:, hi] * w
        out[i] = x.reshape(77, 7, 48).mean(-1)
    return out


def observed(a):
    """Mean and peak of measured demand per window, % of the mean demand of the site."""
    n, stop = len(a["anchors"]), a["split"][-1]
    y = np.full((n, 77, 336), np.nan, "f")
    for i, b in enumerate(a["anchors"]):
        t = np.arange(b, b + 336)
        ok = (t < stop) & (a["clock"][t.clip(max=stop - 1)] == a["clock"][b - 1])
        x = np.where(ok[:, None] & a["ok"][b], a["y"][t.clip(max=stop - 1)] / a["scale"], np.nan)
        y[i] = 100 * x.T
    y = y.reshape(n, 77, 7, 48)
    return y.mean(-1), y.max(-1)


CACHE = RAM.parent / "sense-rolling-1018-20261221/cadence_scores"
KEYS = {
    ("large", "temperature"): "temperature",
    ("large", "solar"): "solar",
    ("base", "temperature"): "basetemperature",
}


def forecasts(a, model, inputs, name, paths=False):
    """Mean and peak of the median forecast per window, NaN where an issue was not run.

    The stored comparison keeps the median forecast minus the measured demand for every issue. It gives the
    issued median where the forecast itself is no longer stored.
    """
    n = len(a["anchors"])
    out = np.full((n, 77, 7, 48), np.nan, "f")
    folder = RAM / "runs" / f"{model}_{inputs}" / name
    key = KEYS.get((model, inputs)) if name == "issued" else None
    for i, b in enumerate(a["anchors"]):
        path = folder / f"{b}.npz"
        if path.exists():
            with np.load(path) as z:
                out[i] = 100 * z["q"][:, :, 1].reshape(77, 7, 48)
        elif key:
            with np.load(CACHE / key / str(b) / "00.npz") as z:
                r = z["residual"]
            t = np.arange(b, b + 336).clip(max=len(a["wall"]) - 1)
            out[i] = 100 * (r + (a["y"][t] / a["scale"]).T).reshape(77, 7, 48)
    return out if paths else (out.mean(-1), out.max(-1))


def frame(a):
    """Site, month, type of day and fortnight of each window. Holidays and the turn of the year are left out."""
    b = a["anchors"][:, None] + 48 * np.arange(7)
    mid = np.minimum(b + 24, len(a["wall"]) - 1)
    end = np.minimum(b + 47, len(a["wall"]) - 1)
    day = pd.DatetimeIndex(a["wall"][mid.ravel()])
    hol = (a["holiday"][b.clip(max=len(a["wall"]) - 1)] + a["holiday"][end]).ravel() > 0
    hol |= ((day.month == 12) & (day.day >= 21)) | ((day.month == 1) & (day.day <= 4))
    w = a["weekday"][b.clip(max=len(a["wall"]) - 1)].ravel()
    kind = np.select([w == 4, w == 5, w == 6], [1, 2, 3], 0)  # windows start at 16:30
    code = (day.year * 100 + day.month).to_numpy() * 10 + kind
    n = len(a["anchors"])
    return dict(
        code=code.reshape(n, 1, 7).repeat(77, 1),
        site=np.arange(77)[None, :, None].repeat(n, 0).repeat(7, 2),
        block=(np.arange(n) // 14)[:, None, None].repeat(77, 1).repeat(7, 2),
        lead=np.arange(7)[None, None].repeat(n, 0).repeat(77, 1),
        use=~hol.reshape(n, 1, 7).repeat(77, 1),
        month=day.month.to_numpy().reshape(n, 1, 7).repeat(77, 1),
    )


def hinge(T):
    return np.stack([np.minimum(T - 12, 0), np.clip(T, 12, 16) - 12, np.maximum(T - 16, 0)], -1)


PARTS = ["below 4", "4-12", "12-16", "16-20", "above 20"]


def curve(T):
    """Five slopes. Demand reacts more strongly below 4 and above 20 deg C (tests in summer_2026.py)."""
    return np.stack(
        [
            np.minimum(T - 4, 0),
            np.clip(T, 4, 12) - 12,
            np.clip(T, 12, 16) - 12,
            np.clip(T, 16, 20) - 16,
            np.maximum(T - 20, 0),
        ],
        -1,
    )


def within(x, g):
    """Subtract the mean of each cell."""
    n = np.bincount(g)
    if x.ndim == 1:
        return x - (np.bincount(g, x) / n)[g]
    return np.stack([within(c, g) for c in x.T], 1)


def fit(X, Y, block, draws=DRAWS):
    """Least squares with a block bootstrap. Y may have several columns, resampled together."""
    ids = np.unique(block)
    A = np.stack([X[block == k].T @ X[block == k] for k in ids])
    C = np.stack([X[block == k].T @ Y[block == k] for k in ids])
    pick = np.random.default_rng(7).multinomial(len(ids), np.ones(len(ids)) / len(ids), draws)
    beta = np.linalg.solve(A.sum(0), C.sum(0))
    boot = np.linalg.solve(np.tensordot(pick, A, 1), np.tensordot(pick, C, 1))
    return beta, boot


def ci(b):
    return np.percentile(b, [2.5, 97.5], axis=0)


def main():
    a = panel()
    f = frame(a)
    inputs = "temperature"
    T = windows(a, variant("issued", a)[0])
    y, ypeak = observed(a)
    have = [
        m
        for m in MODELS
        if (m, inputs) in KEYS
        or len(list((RAM / "runs" / f"{m}_{inputs}/issued").glob("*.npz"))) == 399
    ]
    p = {m: forecasts(a, m, inputs, "issued") for m in have}
    print("models", have)
    service = a["service"][f["site"]]
    cell = pd.factorize((f["site"] * 10_000_000 + f["code"]).ravel())[0].reshape(T.shape)
    rows, exchange, change = [], [], []
    for what, obs, k in [("mean", y, 0), ("peak", ypeak, 1)]:
        Y = np.stack([obs] + [p[m][k] for m in have], -1)
        base = f["use"] & np.isfinite(Y).all(-1)
        for g in range(-1, 3):
            for lead in range(-1, 7):
                ok = base & ((service == g) | (g < 0)) & ((f["lead"] == lead) | (lead < 0))
                c = pd.factorize(cell[ok] * 10 + f["lead"][ok])[0]
                beta, boot = fit(
                    within(hinge(T[ok]), c), within(Y[ok].astype(float), c), f["block"][ok]
                )
                for r, side in [(0, "cold"), (2, "heat")]:
                    for m, name in enumerate(["measured"] + have):
                        lo, hi = ci(boot[:, r, m])
                        q = boot[:, r, m] / boot[:, r, 0]
                        rows.append(
                            (
                                what,
                                g,
                                lead + 1,
                                side,
                                name,
                                beta[r, m],
                                lo,
                                hi,
                                beta[r, m] / beta[r, 0],
                                *ci(q),
                            )
                        )
        for m in have:
            z = forecasts(a, m, inputs, "realised")[k]
            if np.isfinite(z).any((1, 2)).sum() < 195:
                continue
            for season, months in [
                ("year", range(1, 13)),
                ("winter", (11, 12, 1, 2, 3)),
                ("summer", (6, 7, 8)),
            ]:
                for lead in range(-1, 7):
                    ok = (
                        base
                        & np.isfinite(z)
                        & np.isin(f["month"], list(months))
                        & ((f["lead"] == lead) | (lead < 0))
                    )
                    c = pd.factorize((f["site"] * 1000 + f["month"] * 10 + f["lead"])[ok])[0]
                    move = within((z - p[m][k])[ok].astype(float), c)[:, None]
                    err = within((obs - p[m][k])[ok].astype(float), c)[:, None]
                    beta, boot = fit(move, err, f["block"][ok])
                    lo, hi = ci(boot[:, 0, 0])
                    gain = abs(err).mean() - abs(err - move).mean()
                    exchange.append(
                        (what, m, season, lead + 1, beta[0, 0], lo, hi, move.std(), gain, ok.sum())
                    )
        # Reaction to a changed temperature, next to the reaction expected from measured demand.
        for g in range(3):
            for name, d in [("m8", -8), ("m4", -4), ("p4", 4), ("p8", 8)]:
                for m in have:
                    z = forecasts(a, m, inputs, name)[k] - p[m][k]
                    for season, months in [("winter", (12, 1, 2)), ("summer", (6, 7, 8))]:
                        for lead in range(-1, 7):
                            ok = np.isfinite(z) & (service == g) & np.isin(f["month"], months)
                            ok &= (f["lead"] == lead) | (lead < 0)
                            if ok.any():
                                change.append(
                                    (
                                        what,
                                        g,
                                        m,
                                        d,
                                        season,
                                        lead + 1,
                                        z[ok].mean(),
                                        (T[ok] + d).mean(),
                                        ok.sum(),
                                    )
                                )
    rows = pd.DataFrame(
        rows,
        columns=[
            "outcome",
            "group",
            "lead",
            "side",
            "series",
            "slope",
            "lo",
            "hi",
            "ratio",
            "ratio_lo",
            "ratio_hi",
        ],
    )
    exchange = pd.DataFrame(
        exchange,
        columns=["outcome", "model", "season", "lead", "slope", "lo", "hi", "move_sd", "gain", "n"],
    )
    change = pd.DataFrame(
        change,
        columns=[
            "outcome",
            "group",
            "model",
            "shift",
            "season",
            "lead",
            "change",
            "temperature",
            "n",
        ],
    )
    for name, t in [("slopes", rows), ("exchange", exchange), ("changed", change)]:
        t.to_csv(HOME / f"{name}.csv", index=False)
    pd.set_option("display.width", 220)
    s = rows[rows.outcome.eq("mean") & rows.lead.isin([0, 1, 7])]
    s = s.assign(
        v=[
            f"{b:+.2f} [{x:+.2f},{z:+.2f}] {r:.2f}"
            for b, x, z, r in zip(s.slope, s.lo, s.hi, s.ratio, strict=False)
        ]
    )
    print(
        s.pivot(index=["group", "side", "lead"], columns="series", values="v")[
            ["measured"] + have
        ].to_string()
    )
    s = exchange[exchange.outcome.eq("mean")]
    s = s.assign(
        v=[f"{b:.2f} [{x:.2f},{z:.2f}]" for b, x, z in zip(s.slope, s.lo, s.hi, strict=False)]
    )
    print(s.pivot(index=["season", "lead"], columns="model", values="v").to_string())
    s = change[change.outcome.eq("mean") & change.lead.isin([0, 1, 7])]
    print(
        s.pivot(index=["group", "season", "shift", "lead"], columns="model", values="change")
        .round(1)
        .to_string()
    )
    assert GROUPS and PRIVATE and sys


if __name__ == "__main__":
    main()

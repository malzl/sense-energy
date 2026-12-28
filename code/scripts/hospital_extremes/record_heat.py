"""Does demand flatten in heat that no model has seen, and do the forecasts keep up?

1. Measured change of demand per deg C in steps of 2 deg C (site, month and type of day held fixed).
2. Measured minus forecast demand on 24-hour windows that were hotter than every earlier window at the site
   (readings start in the estimation period), on other hot windows and on usual summer windows, by lead day.
Intervals resample fortnights. The number of separate days and fortnights is part of the output, because
record heat comes in few spells.
"""

import numpy as np
import pandas as pd
from collect import get
from response import ci, fit, frame, observed, windows, within
from scenario_base import FOUR, HOME, four, panel
from sites import daily
from weather_inputs import variant

KNOTS = [12, 16, 18, 20, 22]
MODELS = ["regression", "lightgbm", "timexer", "chronos2", "base", "large"]


def steps(t):
    mid = [np.clip(t, a, b) - a for a, b in zip(KNOTS, KNOTS[1:], strict=False)]
    return np.stack([np.minimum(t - 12, 0), *mid, np.maximum(t - 22, 0)], -1)


def measured(a, grp):
    day, use, kind, T, y = daily(a)
    X, u = T.mean(1), np.flatnonzero(use)
    code = ((day.year * 100 + day.month) * 10 + kind).to_numpy()[u]
    rows = []
    for outcome, Y in [("mean", y.mean(1)), ("peak", y.max(1))]:
        for g in range(5):
            j = np.flatnonzero(grp == g) if g < 4 else np.flatnonzero(grp != 1)
            x, v = X[np.ix_(u, j)].ravel(), Y[np.ix_(u, j)].ravel().astype(float)
            c = (j[None] * 10**7 + code[:, None]).ravel()
            b = np.repeat(u[:, None] // 14, len(j), 1).ravel()
            ok = np.isfinite(v) & np.isfinite(x)
            c = pd.factorize(c[ok])[0]
            beta, boot = fit(within(steps(x[ok]), c), within(v[ok], c)[:, None], b[ok])
            lo, hi = ci(boot[:, :, 0])
            edge = ["below 12", "12-16", "16-18", "18-20", "20-22", "above 22"]
            bound = [-99, *KNOTS, 99]
            for k in range(6):
                inside = (x[ok] > bound[k]) & (x[ok] <= bound[k + 1])
                rows.append(
                    (
                        outcome,
                        (FOUR + ["All sites without CHP at acute hospitals"])[g],
                        edge[k],
                        beta[k, 0],
                        lo[k],
                        hi[k],
                        inside.sum(),
                        len(np.unique(b[ok][inside])),
                    )
                )
            gap = boot[:, 5, 0] - boot[:, 2, 0]
            rows.append(
                (
                    outcome,
                    (FOUR + ["All sites without CHP at acute hospitals"])[g],
                    "above 22 minus 16-18",
                    beta[5, 0] - beta[2, 0],
                    *ci(gap),
                    0,
                    0,
                )
            )
    return pd.DataFrame(
        rows, columns=["outcome", "group", "range", "slope", "lo", "hi", "site_days", "fortnights"]
    )


def main():
    a = panel()
    grp = four(a)
    m = measured(a, grp)
    m.to_csv(HOME / "measured_steps.csv", index=False)
    print(m[m.outcome.eq("mean")].round(2).to_string())
    field = variant("realised", a)[0]
    R = windows(a, field)
    first = a["anchors"][0]
    past = np.arange(first % 48 + 48 * 3, first - 48, 48)
    before = dict(a, anchors=past)
    seen = windows(before, field)[:, :, 0]
    top = np.nanmax(seen, axis=0)
    print(
        "earlier maximum of the 24-h mean, mean of sites",
        top.mean().round(1),
        "from",
        pd.Timestamp(a["wall"][past[0]]).date(),
    )
    f = frame(a)
    y, peak = observed(a)
    kind = np.select(
        [top[None, :, None] < R, R > 20, (R > 14) & (R < 18)], ["record", "hot", "usual"], "none"
    )
    g3 = grp[f["site"]]
    when = a["anchors"][:, None, None] // 48 + f["lead"]
    rows = []
    # "realised": the same model with the realised temperature, so that errors of the weather forecast drop out.
    # "issued, same" uses only the issues for which that run exists.
    for name, weather in [(m, w) for m in MODELS for w in ("issued", "realised", "issued, same")]:
        real = get(a, name, "temperature", "realised")
        if weather != "issued" and real is None:
            continue
        z = real if weather == "realised" else get(a, name, "temperature", "issued")
        for outcome, obs in [("mean", y), ("peak", peak)]:
            e = obs - z[outcome]
            if weather == "issued, same":
                e = np.where(np.isfinite(real[outcome]), e, np.nan)
            ok = np.isfinite(e) & f["use"] & np.isin(f["month"], (6, 7, 8))
            for lab in ("record", "hot", "usual"):
                for g in range(-2, 4):
                    for lead in range(8):
                        s = (
                            ok
                            & (kind == lab)
                            & ((g3 == g) if g >= 0 else (g3 != 1) if g == -2 else True)
                            & ((f["lead"] == lead - 1) | (lead == 0))
                        )
                        if not s.any():
                            continue
                        # Hot spells: the target date names the block, so all lead days of one date stay together.
                        block = when[s] // 7
                        ids, inv = np.unique(block, return_inverse=True)
                        n, t = np.bincount(inv), np.bincount(inv, e[s])
                        w = np.random.default_rng(3).multinomial(
                            len(ids), np.ones(len(ids)) / len(ids), 1000
                        )
                        boot = (w @ t) / (w @ n)
                        rows.append(
                            (
                                name,
                                weather,
                                outcome,
                                lab,
                                {-1: "All sites", -2: "Without acute CHP"}.get(g) or FOUR[g],
                                lead,
                                t.sum() / n.sum(),
                                *ci(boot),
                                n.sum(),
                                len(np.unique(when[s])),
                                len(ids),
                            )
                        )
    t = pd.DataFrame(
        rows,
        columns=[
            "model",
            "weather",
            "outcome",
            "days",
            "group",
            "lead",
            "shortfall",
            "lo",
            "hi",
            "windows",
            "dates",
            "weeks",
        ],
    )
    t.to_csv(HOME / "record_heat.csv", index=False)
    s = t[t.outcome.eq("mean") & t.lead.eq(0)]
    s = s.assign(
        v=[
            f"{b:+.1f} [{l:+.1f},{h:+.1f}] n{n} d{d} w{w}"
            for b, l, h, n, d, w in zip(  # noqa: E741
                s.shortfall, s.lo, s.hi, s.windows, s.dates, s.weeks, strict=False
            )
        ]
    )  # noqa: E741
    print(s.pivot(index=["days", "group", "weather"], columns="model", values="v").to_string())
    s = t[
        t.outcome.eq("mean")
        & t.group.isin(["All sites", "Without acute CHP"])
        & t.days.eq("record")
    ]
    print(
        s.assign(
            v=[
                f"{b:+.1f} [{l:+.1f},{h:+.1f}]"
                for b, l, h in zip(s.shortfall, s.lo, s.hi, strict=False)  # noqa: E741
            ]
        )
        .pivot(index=["group", "weather", "lead"], columns="model", values="v")
        .to_string()
    )  # noqa: E741


if __name__ == "__main__":
    main()

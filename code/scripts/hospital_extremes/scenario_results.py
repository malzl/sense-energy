"""Change of grid demand in each scenario, by model, clinical group, season and lead day.

Change = forecast with the scenario weather minus forecast with the issued weather forecast, for the same issue and
site, in % of the mean demand of the site. "relation" is the change expected from the meter readings: temperature
change times the measured change of demand per deg C of the group (five slopes with changes at 4, 12, 16 and 20 deg C, with
site, month and type of day held fixed). Intervals: fortnights of issues for the models, fortnights of readings for the relation.
Events: also the hottest (coldest) 5% of the windows of each site in the event.
"""

import sys

import numpy as np
import pandas as pd
from collect import get
from response import PARTS, ci, curve, fit, frame, windows, within
from scenario_base import FOUR, HOME, four, panel
from sites import daily
from weather_inputs import variant

MODELS = ["regression", "lightgbm", "timexer", "chronos2", "base", "large"]
SEASONS = {"summer": (6, 7, 8), "winter": (12, 1, 2), "year": tuple(range(1, 13))}
CLIMATE = ["g2", "g3", "g4"]
EVENTS = {"s2022": "summer", "s2026": "summer", "w2010": "winter"}
SHIFTS = ["m8", "m4", "p4", "p8"]


def relation(a, grp, draws=1000):
    """Change per deg C [draw, part of the curve] of the daily mean and daily peak by group. Draw 0 is the estimate."""
    day, use, kind, T, y = daily(a)
    X, u = T.mean(1), np.flatnonzero(use)
    code = ((day.year * 100 + day.month) * 10 + kind).to_numpy()[u]
    out = {}
    for outcome, Y in [("mean", y.mean(1)), ("peak", y.max(1))]:
        for g in range(4):
            j = np.flatnonzero(grp == g)
            x, v = X[np.ix_(u, j)].ravel(), Y[np.ix_(u, j)].ravel().astype(float)
            c = (j[None] * 10**7 + code[:, None]).ravel()
            b = np.repeat(u[:, None] // 14, len(j), 1).ravel()
            ok = np.isfinite(v) & np.isfinite(x)
            c = pd.factorize(c[ok])[0]
            beta, boot = fit(within(curve(x[ok]), c), within(v[ok], c)[:, None], b[ok], draws)
            out[outcome, g] = np.vstack([beta[:, 0], boot[:, :, 0]])
    return out


def main():
    a = panel()
    grp = four(a)
    f = frame(a)
    n = len(a["anchors"])
    g3 = grp[f["site"]]
    slopes = relation(a, grp)
    for (o, g), s in slopes.items():
        lo, hi = ci(s[1:])
        print(
            f"{o:5s} {FOUR[g]:20s}",
            "  ".join(
                f"{p}: {s[0, i]:+.2f} [{lo[i]:+.2f}, {hi[i]:+.2f}]" for i, p in enumerate(PARTS)
            ),
        )
    pd.DataFrame(
        [
            (o, FOUR[g], k, s[0, i], *ci(s[1:, i]))
            for (o, g), s in slopes.items()
            for i, k in enumerate(PARTS)
        ],
        columns=["outcome", "group", "side", "slope", "lo", "hi"],
    ).to_csv(HOME / "relation.csv", index=False)
    T0 = windows(a, variant("issued", a)[0])
    eighth = np.isin(np.arange(n), np.arange(0, n, 8))[:, None, None]
    w = np.random.default_rng(3).multinomial(29, np.ones(29) / 29, 1000)
    rows = []
    for name in SHIFTS + CLIMATE + list(EVENTS) + [e + g for e in EVENTS for g in ("g2", "g4")]:
        T1 = windows(a, variant(name, a)[0])
        dh = curve(T1) - curve(T0)
        event = EVENTS.get(name[:5])
        sets = {"all": np.ones_like(T1, bool)}
        if event:
            inside = np.isin(f["month"], SEASONS[event])
            x = np.where(inside, T1, np.nan).transpose(1, 0, 2).reshape(77, -1)
            cut = np.nanquantile(x, 0.95 if event == "summer" else 0.05, axis=1)[None, :, None]
            sets["extreme"] = inside & ((cut < T1) if event == "summer" else (cut > T1))
        third = {}
        for s, m in SEASONS.items():
            b = np.flatnonzero(np.isin(a["month"][a["anchors"]], m))
            third[s] = np.isin(np.arange(n), b[::3])[:, None, None]
        for model in ["relation"] + MODELS:
            z = None
            if model != "relation":
                z, z0 = get(a, model, "temperature", name), get(a, model, "temperature", "issued")
                if z is None or z0 is None:
                    continue
            for season, months in SEASONS.items():
                if event and season != event:
                    continue
                for days, inside in sets.items():
                    for issues in ("all", "common"):
                        keep = np.isin(f["month"], months) & inside
                        if issues == "common":
                            keep = keep & (third[season] if event else eighth)
                        for outcome in ("mean", "peak"):
                            v = np.full(T1.shape, 0.0) if z is None else z[outcome] - z0[outcome]
                            for g in range(4):
                                for lead in range(8):
                                    ok = (
                                        keep
                                        & (g3 == g)
                                        & np.isfinite(v)
                                        & ((f["lead"] == lead - 1) | (lead == 0))
                                    )
                                    if ok.sum() < 5:
                                        continue
                                    if z is None:
                                        c = slopes[outcome, g] @ dh[ok].mean(0)
                                        value, (lo, hi) = c[0], ci(c[1:])
                                    else:
                                        k = np.bincount(f["block"][ok], minlength=29)
                                        t = np.bincount(f["block"][ok], v[ok], 29)
                                        boot = (w @ t) / np.maximum(w @ k, 1)
                                        value, (lo, hi) = t.sum() / k.sum(), ci(boot[w @ k > 0])
                                    rows.append(
                                        (
                                            name,
                                            model,
                                            season,
                                            days,
                                            issues,
                                            outcome,
                                            FOUR[g],
                                            lead,
                                            value,
                                            lo,
                                            hi,
                                            (T1 - T0)[ok].mean(),
                                            T1[ok].mean(),
                                            ok.any((1, 2)).sum(),
                                        )
                                    )
        print(name, flush=True)
    t = pd.DataFrame(
        rows,
        columns=[
            "scenario",
            "model",
            "season",
            "days",
            "issues",
            "outcome",
            "group",
            "lead",
            "change",
            "lo",
            "hi",
            "warming",
            "temperature",
            "n_issues",
        ],
    )
    t.to_csv(HOME / "scenario_changes.csv", index=False)
    pd.set_option("display.width", 250)
    s = t[t.outcome.eq("mean") & t.lead.eq(0) & t.issues.eq("all")]
    print(
        s.pivot_table(
            index=["scenario", "days", "season", "group"],
            columns="model",
            values="change",
            sort=False,
        )
        .round(1)
        .to_string()
    )
    assert sys


if __name__ == "__main__":
    main()

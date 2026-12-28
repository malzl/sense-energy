"""How much more (less) likely has weather become that brings high hospital demand? The usual question of attribution studies.

240 summers (winters) of 12 climate models at 1.5 deg C of global warming (today) and 240 of 1950 to 1969. Daily temperature at the 77 sites
becomes daily demand with the curves of the meter readings (response.curve, one for each clinical group), relative to the mean of today's
season. The buildings stay as they are now: only the weather changes. No forecast is used.

day       highest daily demand of the season; five     highest mean of five days in a row; days   number of days above the level that is
exceeded on 5% of days today. For "day" and "five", the event is the level that today comes once in 10 or once in 20 seasons.
ratio     probability today / probability in 1950 to 1969. "measured": today's days minus the warming measured in Central England
(HadCET, 2017-2026 against 1950-1969) instead of the days that the models give for 1950 to 1969.
Intervals: climate models, years of each model and fortnights of the readings are resampled together.

    python likelihood.py [winter]        writes likelihood.csv and likelihood_seasons.csv
"""

import sys

import numpy as np
import pandas as pd
from climate import cells, load_window
from counterfactual import table
from past_climate import MEASURED, SUMMER, WINTER, early
from response import curve
from scenario_base import HOME, RAM, four, panel
from summers import coefficients

DRAWS = 1000


def seasons(model, year, ij, winter, past):
    """Daily mean temperature [year, day, site]; every year gets the same number of days."""
    use = WINTER if winter else SUMMER
    (hi, mon), (lo, _) = (
        early(model, f, ij, winter) if past else load_window(model, year, f, ij)
        for f in ("tasmax", "tasmin")
    )
    x = ((hi + lo) / 2)[np.isin(mon, use)]
    return x[: len(x) // 20 * 20].reshape(20, -1, x.shape[1])


def main():
    a, winter = panel(), "winter" in sys.argv
    grp, scale = four(a), np.asarray(a["scale"], float)
    _, d = table(a)
    valid = d["use"] & np.isfinite(d["T"]) & np.isfinite(d["y"])
    co = coefficients(a, d, grp, valid, "y", DRAWS)  # [group][draw, slope]
    ij = cells(a)
    level = pd.read_csv(RAM / "warming_levels.csv").query("level == 1.5").set_index("model").year
    shift = MEASURED["winter" if winter else "summer"]
    weight = {
        "All sites": np.ones(77), "All sites, demand-weighted": scale, "Without acute CHP": (grp != 1) * 1.0, "Without acute CHP, demand-weighted": (grp != 1) * scale,
        "Acute": (grp < 2) * 1.0, "Other inpatient": (grp == 2) * 1.0, "Other clinical": (grp == 3) * 1.0,
    }  # fmt: skip
    names, X, warm = (
        list(weight),
        {k: [] for k in ("today", "past", "measured")},
        {"today": [], "past": []},
    )
    for m in level.index:
        now, old = seasons(m, int(level[m]), ij, winter, False), seasons(m, 0, ij, winter, True)
        warm["today"].append(now.mean((1, 2))), warm["past"].append(old.mean((1, 2)))
        n = min(now.shape[1], old.shape[1])
        for k, t in (("today", now), ("past", old), ("measured", now - shift)):
            c = curve(np.nan_to_num(t[:, :n], nan=np.nanmean(t)))
            X[k].append(
                np.stack(
                    [
                        np.stack(
                            [
                                np.einsum("ydsk,s->ydk", c[:, :, grp == g], w[grp == g] / w.sum())
                                for g in range(4)
                            ],
                            2,
                        )
                        for w in weight.values()
                    ]
                )
            )
    print(
        "mean temperature today and in 1950-69",
        np.mean(warm["today"]).round(2),
        np.mean(warm["past"]).round(2),
    )
    days = min(x.shape[2] for v in X.values() for x in v)
    X = {
        k: np.stack([x[:, :, :days] for x in v], 1) for k, v in X.items()
    }  # [weight, model, year, day, group, slope]
    B = np.stack([co[g] for g in range(4)], 1)  # [draw, group, slope]
    rng, rows, kept = np.random.default_rng(12), [], []
    for i, name in enumerate(names):
        got = {}
        for r in range(DRAWS + 1):
            y = {k: np.einsum("mydgk,gk->myd", v[i], B[r]) for k, v in X.items()}
            if r:
                m = rng.integers(12, size=12)
                q = [rng.integers(20, size=(12, 20)) for _ in y]
                y = {
                    k: v[m[:, None], p]
                    for (k, v), p in zip(y.items(), [q[0], q[1], q[0]], strict=False)
                }
            ref = y["today"].mean()
            one = {k: (v - ref).max(-1).ravel() for k, v in y.items()}
            c = {
                k: np.cumsum(np.concatenate([np.zeros((*v.shape[:2], 1)), v - ref], -1), -1)
                for k, v in y.items()
            }
            five = {k: ((v[..., 5:] - v[..., :-5]) / 5).max(-1).ravel() for k, v in c.items()}
            cut = np.quantile(y["today"], 0.95)
            for k in ("past", "measured"):
                for what, v in (("day", one), ("five", five)):
                    for years in (10, 20):
                        e = np.quantile(v["today"], 1 - 1 / years)
                        p1, p0 = (v["today"] > e).mean(), max((v[k] > e).mean(), 0.5 / len(v[k]))
                        got.setdefault((k, what, f"once in {years}"), []).append(
                            (e, 100 * p1, 100 * p0, p1 / p0, v["today"].mean() - v[k].mean())
                        )
                got.setdefault((k, "days", "5% of days"), []).append(
                    (
                        cut - ref,
                        100 * (y["today"] > cut).mean(),
                        100 * (y[k] > cut).mean(),
                        0.05 / max((y[k] > cut).mean(), 1e-4),
                        y["today"].mean() - y[k].mean(),
                    )
                )
            if not r:
                kept += [
                    (name, k, x, z) for k in one for x, z in zip(one[k], five[k], strict=False)
                ]
        for (k, what, event), v in got.items():
            v = np.array(v)
            rows.append(
                (
                    name,
                    k,
                    what,
                    event,
                    *v[0],
                    *np.percentile(v[1:, 3], [2.5, 97.5]),
                    *np.percentile(v[1:, 2], [2.5, 97.5]),
                    *np.percentile(v[1:, 4], [2.5, 97.5]),
                )
            )
    s = "winter" if winter else "summer"
    t = pd.DataFrame(
        rows,
        columns=[
            "group",
            "past",
            "measure",
            "event",
            "level",
            "today",
            "before",
            "ratio",
            "change",
            "lo",
            "hi",
            "before_lo",
            "before_hi",
            "change_lo",
            "change_hi",
        ],
    )
    t.insert(0, "season", s)
    k = pd.DataFrame(kept, columns=["group", "climate", "day", "five"])
    k.insert(0, "season", s)
    for file, new in (("likelihood", t), ("likelihood_seasons", k)):
        f = HOME / f"{file}.csv"
        if f.exists():
            old = pd.read_csv(f)
            new = pd.concat([old[old.season.ne(s)], new])
        new.to_csv(f, index=False)
    pd.set_option("display.width", 220, "display.max_rows", 200)
    print(t.drop(columns="season").round(2).to_string(index=False))


if __name__ == "__main__":
    main()

"""Weather extremes and hospital demand in the 2030s and 2040s.

Global warming by year: IPCC AR6 WGI, data of Figure SPM.8a (ipcc_annual.csv; https://dap.ceda.ac.uk/badc/ar6_wg1/data/spm/spm_08).
The step of a decade is its mean warming minus the mean of 2025 and 2026 of the same scenario; for a past event, minus the year of the event.
Runs and climate models give the change at steps of 0.5, 1.5 and 2.5 deg C (2, 3 and 4 against 1.5 deg C of warming); between them we interpolate.

    python decades.py weather      how often and how strong extremes are (12 climate models), decade_weather.csv
    python decades.py demand       change in demand, decade_demand.csv
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scenario_base import HOME, RAM, panel

SSP = ["SSP1-2.6", "SSP2-4.5", "SSP5-8.5"]
DECADES = {"2030s": (2030, 2039), "2040s": (2040, 2049)}
YEAR = {"s2022": (2022, 2022), "s2026": (2026, 2026), "w2010": (2010, 2011), "c2018": (2018, 2018)}


def steps():
    """Warming of each decade against 2025-2026 or against the year of an event: best estimate and 5 to 95% range."""
    t = pd.read_csv(HOME / "ipcc_annual.csv")
    past = t[t.scenario.eq("Historical")]
    rows = []
    for s in SSP:
        g = pd.concat([past[past.year < 2015], t[t.scenario.eq(s)]]).set_index("year")[
            ["best", "low", "high"]
        ]
        for d, (a, b) in DECADES.items():
            for name, (c, e) in {"present": (2025, 2026), **YEAR}.items():
                x = g.loc[a:b].mean() - g.loc[c:e].mean()
                rows.append((s, d, name, g.loc[a:b].best.mean(), x.best, x.low, x.high))
    return pd.DataFrame(
        rows, columns=["scenario", "decade", "since", "warming", "best", "low", "high"]
    )


def one(job):
    """Frequency and strength of the extremes of the 1.5 deg C window in the other windows of one climate model."""
    from climate import load_window
    from rich_weather import window

    m, years, ij = job
    ref, rows = {}, []
    for level, year in sorted(years.items()):
        x, mon = {}, {}
        hi, mh = load_window(m, year, "tasmax", ij)
        lo, _ = load_window(m, year, "tasmin", ij)
        x["temperature"], mon["temperature"] = (hi + lo) / 2, mh
        x["irradiance"], mon["irradiance"] = load_window(m, year, "rsds", ij)
        r, mr = window(m, year, "pr", ij, 10)
        if r is not None:
            x["rain"], mon["rain"] = r, mr
        for name, field, months, p in (
            ("hottest 5%, summer", "temperature", (6, 7, 8), 0.95), ("coldest 5%, winter", "temperature", (12, 1, 2), 0.05),
            ("wettest 5%, year", "rain", range(1, 13), 0.95), ("wettest 1%, year", "rain", range(1, 13), 0.99),
            ("wettest 5%, winter", "rain", (12, 1, 2), 0.95), ("wettest 5%, summer", "rain", (6, 7, 8), 0.95),
            ("brightest 5%, summer", "irradiance", (6, 7, 8), 0.95), ("darkest 5%, winter", "irradiance", (12, 1, 2), 0.05),
        ):  # fmt: skip
            if field not in x:
                continue
            v = x[field][np.isin(mon[field], list(months))]
            if level == 1.5:
                ref[name] = np.nanquantile(v, p, axis=0)
            if name not in ref:
                continue
            up = p > 0.5
            often = np.nanmean(v > ref[name] if up else v < ref[name], 0)
            cut = np.nanquantile(v, p, axis=0)
            strength = np.array(
                [
                    v[:, j][v[:, j] >= cut[j] if up else v[:, j] <= cut[j]].mean()
                    for j in range(v.shape[1])
                ]
            )
            rows.append((m, level, name, 100 * often.mean(), strength.mean(), v.mean()))
    return rows


def weather():
    from climate import cells

    a = panel()
    w = pd.read_csv(RAM / "warming_levels.csv")
    ij = cells(a)
    jobs = [
        (m, {float(r.level): int(r.year) for r in g.itertuples()}, ij)
        for m, g in w.groupby("model")
    ]
    with ProcessPoolExecutor(6) as pool:
        t = pd.DataFrame(
            [r for rows in pool.map(one, jobs) for r in rows],
            columns=["model", "level", "extreme", "days", "strength", "mean"],
        )
    t.to_csv(HOME / "climate_extremes.csv", index=False)
    s, out = steps().query("since == 'present'"), []
    for name, g in t.groupby("extreme", sort=False):
        relative = (
            "rain" in name
            or "wettest" in name
            or "est 5%, summer" in name
            and "bright" in name
            or "darkest" in name
        )
        for r in s.itertuples():
            got = []
            for _, d in g.groupby("model"):
                d = d.sort_values("level")
                if len(d) < 2:
                    continue
                x = d.level.to_numpy() - 1.5
                size = (
                    100 * (d.strength / d.strength.iloc[0] - 1)
                    if relative
                    else d.strength - d.strength.iloc[0]
                )
                got.append([np.interp(r.best, x, d.days), np.interp(r.best, x, size)])
            got = np.array(got)
            for k, what in enumerate(("days", "strength")):
                out.append(
                    (
                        name,
                        r.scenario,
                        r.decade,
                        r.warming,
                        r.best,
                        what,
                        "%" if relative or what == "days" else "deg C",
                        *np.percentile(got[:, k], [50, 0, 100]),
                        len(got),
                        100 * np.mean(got[:, k] > (5 if "5%" in name else 1) * (k == 0)),
                    )
                )
    o = pd.DataFrame(
        out,
        columns=[
            "extreme",
            "scenario",
            "decade",
            "warming",
            "step",
            "measure",
            "unit",
            "median",
            "lowest",
            "highest",
            "models",
            "share_more",
        ],
    )
    o.to_csv(HOME / "decade_weather.csv", index=False)
    pd.set_option("display.width", 220)
    print(
        t.pivot_table(
            index=["extreme"], columns="level", values="days", aggfunc="median", sort=False
        )
        .round(2)
        .to_string()
    )
    print(o[o.scenario.eq("SSP2-4.5")].round(2).to_string())


def demand():
    t = pd.read_csv(HOME / "rich_changes.csv").query("lead == 0 and issues == 'own'")
    s, rows = steps(), []
    runs = {
        "present": ("", {"summer": "summer", "winter": "winter", "year": "year"}),
        **{k: (k, None) for k in YEAR},
    }
    for since, (event, _) in runs.items():
        names = {0.0: event, 0.5: f"{event}g2", 1.5: f"{event}g3", 2.5: f"{event}g4"}
        g = t[t.scenario.isin([n for n in names.values() if n])]
        for key, d in g.groupby(["model", "season", "days", "outcome", "group"], sort=False):
            d = d.set_index("scenario")
            have = [(x, n) for x, n in names.items() if n in d.index]
            if not event:
                x, v = [0.0], {c: [0.0] for c in ("change", "lo", "hi")}
            else:
                x, v = [], {c: [] for c in ("change", "lo", "hi")}
            for step, n in have:
                x.append(step)
                for c in v:
                    v[c].append(d.at[n, c])  # noqa: PD008
            if len(x) < 2 or x[0]:
                continue
            if event:  # the event as it was
                rows.append(
                    (
                        since,
                        *key,
                        "",
                        "as it was",
                        0.0,
                        *(v[c][0] for c in ("change", "lo", "hi")),
                        np.nan,
                        np.nan,
                    )
                )
            for r in s[s.since.eq(since)].itertuples():
                f = lambda c, at: float(np.interp(at, x, v[c]))  # noqa: E731, B023
                rows.append(
                    (
                        since,
                        *key,
                        r.scenario,
                        r.decade,
                        r.best,
                        f("change", r.best),
                        *sorted((f("lo", r.best), f("hi", r.best))),
                        f("change", r.low),
                        f("change", r.high),
                    )
                )
    o = pd.DataFrame(
        rows,
        columns=[
            "weather",
            "model",
            "season",
            "days",
            "outcome",
            "group",
            "scenario",
            "decade",
            "step",
            "change",
            "lo",
            "hi",
            "low_warming",
            "high_warming",
        ],
    )
    o.to_csv(HOME / "decade_demand.csv", index=False)
    pd.set_option("display.width", 220)
    print(s.round(2).to_string())
    k = o[
        o.outcome.eq("mean")
        & o.days.eq("extreme")
        & o.model.isin(["large", "regression"])
        & o.scenario.isin(["", "SSP2-4.5"])
    ]
    print(
        k.pivot_table(
            index=["weather", "season", "group"],
            columns=["model", "decade"],
            values="change",
            sort=False,
        )
        .round(1)
        .to_string()
    )


if __name__ == "__main__":
    {"weather": weather, "demand": demand}[sys.argv[1]]()

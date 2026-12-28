"""The weather forecasts of the test period without the warming since 1950 to 1969 (temperature only; the other variables stay).

For each of the 12 climate models: quantiles of daily maximum and minimum in each month, 1950 to 1969 minus the window at 1.5 deg C of
global warming (today). The median over the models is added to each forecast by month and place of the day in its month, as for the
warmer climates (climate.apply), with the opposite sign.

past         the issued forecasts without this warming: attribution with a real forecast ("forecast-based attribution")
pastcet      the same change, scaled to the warming measured in Central England (HadCET, 2017-2026 minus 1950-1969)
s2026past    the summer of 2026 without the warming

pastw        as past, for December to February

    python past_climate.py [winter]          writes RAM/rich/<name>.npz and past_warming.csv; "winter" writes pastw only
"""

import sys

import numpy as np
import pandas as pd
from climate import Q, apply, cells, load_window
from rich_weather import FIELDS, OUT, save
from run_rich import weather
from scenario_base import HOME, PRIVATE, RAM, panel
from weather_inputs import months

SUMMER, WINTER = (6, 7, 8), (12, 1, 2)
MEASURED = {"summer": 1.62, "winter": 1.81}  # HadCET, deg C


def early(model, field, ij, winter):
    x, mon = [], []
    for y in range(1950, 1970):
        with np.load(
            RAM / ("nex_early_winter" if winter else "nex_early") / f"{model}_{y}_{field}.npz"
        ) as z:
            v = z["x"][:, ij[0], ij[1]].astype("f")
            mon.append(z["mon"])
        x.append(np.where(v == -32768, np.nan, v / 100))
    return np.concatenate(x), np.concatenate(mon)


def changes(a, season):
    """[model, maximum or minimum, month, quantile, site]"""
    ij = cells(a)
    level = pd.read_csv(RAM / "warming_levels.csv").query("level == 1.5").set_index("model").year
    use = SUMMER if season == "summer" else WINTER
    out = np.zeros((len(level), 2, 12, len(Q), 77), "f")
    for i, m in enumerate(level.index):
        for k, field in enumerate(("tasmax", "tasmin")):
            now, now_mon = load_window(m, int(level[m]), field, ij)
            old, old_mon = early(m, field, ij, season == "winter")
            for s in use:
                out[i, k, s - 1] = np.nanquantile(old[old_mon == s], Q, axis=0) - np.nanquantile(
                    now[now_mon == s], Q, axis=0
                )
    return list(level.index), out


def main():
    a = panel()
    W, seasons = weather("issued"), ["winter" if "winter" in sys.argv else "summer"]
    mon = months(a, W["temp"].shape)
    total, rows = np.ones((3, 12, len(Q), 77), "f"), []
    total[:2] = 0
    scaled = total.copy()
    for season in seasons:
        names, d = changes(a, season)
        use = np.array(SUMMER if season == "summer" else WINTER) - 1
        by_model = d[:, :, use].mean((1, 2, 3, 4))
        c = np.median(d, 0)
        mean = c[:, use].mean()
        total[:2] += c
        scaled[:2] += c * -MEASURED[season] / mean
        extreme = d[:, :, use][:, :, :, -1 if season == "summer" else 0].mean((1, 2, 3))
        rows += [(season, n, v, e) for n, v, e in zip(names, by_model, extreme, strict=False)] + [
            (season, "median", mean, np.median(extreme))
        ]
        print(
            season,
            "change without the warming",
            mean.round(2),
            "models",
            np.sort(by_model).round(1),
            "| most extreme days",
            np.median(extreme).round(2),
        )
        np.savez(PRIVATE / f"past_changes_{season}.npz", models=names, d=d)
    t, f = (
        pd.DataFrame(rows, columns=["season", "model", "change", "change_extreme"]),
        HOME / "past_warming.csv",
    )
    if f.exists():
        t = pd.concat([pd.read_csv(f).query("season != @seasons[0]"), t])
    t.to_csv(f, index=False)
    for name, c in (
        (("past", total), ("pastcet", scaled)) if seasons == ["summer"] else (("pastw", total),)
    ):
        save(name, dict(W, temp=apply(a, W["temp"], W["sun_mean"], c)[0].astype("f")))
    if seasons == ["summer"]:
        x = weather("s2026")
        new = apply(a, x["temp"], x["sun_mean"], total, like=W["temp"])[0]
        hit = np.isin(mon, SUMMER) & (np.abs(x["temp"] - W["temp"]).max(1) > 1e-4)
        save("s2026past", dict(x, temp=np.where(hit[:, None], new, x["temp"]).astype("f")))
    k = np.isin(mon, SUMMER if seasons == ["summer"] else WINTER)
    print(
        "mean change of the issued forecasts",
        (weather("past" if seasons == ["summer"] else "pastw")["temp"] - W["temp"])
        .transpose(0, 2, 1)[k]
        .mean()
        .round(2),
        FIELDS[0],
        OUT.name,
    )


if __name__ == "__main__":
    main()

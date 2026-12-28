"""Scenarios that change only rain or only irradiance: every day of the test period gets the rain or the irradiance of an extreme day.

wet     the mean of the wettest 5% of days of the month at the site; dry: no rain
dark    the mean of the darkest 5% of days of the month at the site; bright: of the brightest 5%
The library of days is the day-ahead forecast of the whole record, so the level is that of the forecasts. All other variables stay
as issued. These runs show how a model reacts to one variable; in reality a wet day is also dark and humid.

    python single_weather.py       writes RAM/rich/{wet,dry,dark,bright}.npz
"""

import numpy as np
from rich_weather import FIELDS, OUT, issued
from scenario_base import panel
from weather_inputs import months


def extreme(a, x, mon, share, top):
    """Six-hourly profile of the extreme days, by month and site, put on every step of the same month."""
    day, first = x[:, :, 4:8].astype(float), mon[:, 5]
    out = np.empty_like(x)
    for m in range(1, 13):
        k = np.flatnonzero((first == m) & np.isfinite(day).all((1, 2)))
        n = max(round(share * len(k)), 3)
        order = np.argsort(day[k].mean(-1), axis=0)
        pick = order[-n:] if top else order[:n]
        profile = np.stack([day[k[pick[:, j]], j].mean(0) for j in range(77)])
        for s in range(x.shape[2]):
            hit = mon[:, s] == m
            out[hit, :, s] = profile[:, s % 4]
    return out


def main():
    a, W = panel(), issued()
    mon = months(a, W["temp"].shape)
    sets = {
        "wet": ("rain_mean", extreme(a, W["rain_mean"], mon, 0.05, True)), "dry": ("rain_mean", np.zeros_like(W["rain_mean"])),
        "dark": ("sun_mean", extreme(a, W["sun_mean"], mon, 0.05, False)), "bright": ("sun_mean", extreme(a, W["sun_mean"], mon, 0.05, True)),
    }  # fmt: skip
    for name, (k, v) in sets.items():
        assert np.isfinite(v[-420:]).all(), name
        np.savez(OUT / f"{name}.npz", **{f: (v if f == k else W[f]).astype("f") for f in FIELDS})
        for season, use in (("summer", (6, 7, 8)), ("winter", (12, 1, 2))):
            r = np.isin(mon[:, 5], use)
            print(
                name,
                season,
                k,
                "issued",
                W[k][r][:, :, 4:8].mean().round(2),
                "scenario",
                v[r][:, :, 4:8].mean().round(2),
                flush=True,
            )


if __name__ == "__main__":
    main()

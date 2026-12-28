"""Weather forecasts that replace the issued forecast in a scenario. Layout [run, site, six-hourly step].

issued          the forecast as it was issued
realised        ERA5 at the same places and times, moved to the level of the day-ahead forecasts
m8 m4 p4 p8     issued forecast minus 8, minus 4, plus 4 and plus 8 deg C at all seven days
dark, bright    irradiance of a cloudy or a sunny day for the month and hour (10th and 90th percentile
                of the day-ahead forecasts at the site in the estimation period)
p4dark ...      the same irradiance with plus 4 deg C
Other names load the climate and event files that climate.py and events.py write.
"""

import numpy as np
import pandas as pd
from scenario_base import PRIV, PRIVATE, RAM, realised

STEPS = np.arange(4, 8)  # day-ahead steps, 24 to 42 h
SHIFT = {"m8": -8, "m4": -4, "p4": 4, "p8": 8}


def issued():
    with np.load(PRIV / "main_weather.npz") as w:
        return w["temp"], w["sun_mean"]


def months(a, shape):
    """Month of each run and step (UTC)."""
    day = pd.to_datetime(a["wall"][::48])[: shape[0]]
    hour = pd.to_timedelta(6 * np.arange(shape[2]), unit="h")
    return np.stack([(day + h).month for h in hour], 1).astype(int)


def moved(a, T, R, scale=False):
    """Move ERA5 to the level of the day-ahead forecasts, by site, month and hour (estimation period)."""
    tr, te = a["split"][:2] // 48
    mon = months(a, T.shape)
    out = R.copy()
    for m in range(1, 13):
        for h in range(4):
            days = np.flatnonzero(mon[:, 4 + h] == m)
            days = days[(days >= tr) & (days < te)]
            x, r = T[days][:, :, 4 + h], R[days][:, :, 4 + h]
            steps = np.arange(h, T.shape[2], 4)
            for s in steps:
                k = mon[:, s] == m
                if scale:
                    out[k, :, s] = R[k][:, :, s] * (x.mean(0) / np.maximum(r.mean(0), 1))
                else:
                    out[k, :, s] = R[k][:, :, s] + (x - r).mean(0)
    return out


def percentile_sun(a, S, level):
    tr, te = a["split"][:2] // 48
    mon = months(a, S.shape)
    out = np.empty_like(S)
    for m in range(1, 13):
        for h in range(4):
            days = np.flatnonzero(mon[:, 4 + h] == m)
            days = days[(days >= tr) & (days < te)]
            v = np.quantile(S[days][:, :, 4 + h], level, axis=0)
            for s in range(h, S.shape[2], 4):
                out[mon[:, s] == m, :, s] = v
    return out


def variant(name, a):
    T, S = issued()
    if name == "issued":
        return T, S
    if name == "realised":
        R, Q = realised(a, T.shape)
        return moved(a, T, R).astype("f"), np.maximum(moved(a, S, Q, True), 0).astype("f")
    if name in SHIFT:
        return T + np.float32(SHIFT[name]), S
    if name.endswith(("dark", "bright")):
        S = percentile_sun(a, S, 0.1 if name.endswith("dark") else 0.9)
        return T + np.float32(4 * name.startswith("p4")), S
    for folder in (PRIVATE, RAM):
        if (folder / f"weather_{name}.npz").exists():
            with np.load(folder / f"weather_{name}.npz") as z:
                return z["temp"], z["sun"] if "sun" in z.files else S
    raise KeyError(name)

"""Maps of the change of the hottest summer days and the coldest winter nights over England at 2, 3 and 4 deg C.

Change of the 95th percentile of daily maximum temperature (June to August) and of the 5th percentile of daily
minimum temperature (December to February) in 20-year windows, against the 1.5 deg C window of the same model.
Median over the models at each 0.25 degree cell. The output has no site information.
"""

import numpy as np
import pandas as pd
from climate import LEVELS, NEX
from scenario_base import HOME, RAM


def window(model, year, field, months):
    out = []
    for y in range(year - 9, year + 11):
        with np.load(NEX / f"{model}_{y}_{field}.npz") as z:
            x = z["x"]
        n = len(x)
        edges = (
            np.cumsum([30] * 11)
            if n == 360
            else np.cumsum([31, 28 + (n == 366), 31, 30, 31, 30, 31, 31, 30, 31, 30])
        )
        mon = 1 + np.searchsorted(edges, np.arange(n), side="right")
        out.append(x[np.isin(mon, months)])
    x = np.concatenate(out).astype("f")
    x[x == -32768] = np.nan
    return x / 100


def main():
    w = pd.read_csv(RAM / "warming_levels.csv")
    with np.load(next(NEX.glob("*_tasmax.npz"))) as z:
        lat, lon = z["lat"], (z["lon"] + 180) % 360 - 180
    models = list(w.model.unique())
    out = np.full((2, len(models), 4, len(lat), len(lon)), np.nan, "f")
    for i, m in enumerate(models):
        for level, year in w[w.model.eq(m)][["level", "year"]].to_numpy():
            for k, (field, months, q) in enumerate(
                [("tasmax", (6, 7, 8), 0.95), ("tasmin", (12, 1, 2), 0.05)]
            ):
                x = window(m, int(year), field, months)
                land = np.isfinite(x).all(0)
                v = np.full(land.shape, np.nan, "f")
                v[land] = np.quantile(x[:, land], q, axis=0)
                out[k, i, LEVELS.index(level)] = v
        print(m, flush=True)
    d = out - out[:, :, :1]
    med = np.nanmedian(d, axis=1)
    np.savez(
        HOME / "warming_maps.npz",
        change=med,
        lat=lat,
        lon=lon,
        models=models,
        n=np.isfinite(d[0]).any((2, 3)).sum(0),
    )
    for k, name in enumerate(["hottest summer days", "coldest winter nights"]):
        for j, level in enumerate(LEVELS):
            print(
                name,
                level,
                "median and range over land",
                np.nanmedian(med[k, j]).round(2),
                np.nanmin(med[k, j]).round(2),
                np.nanmax(med[k, j]).round(2),
            )


if __name__ == "__main__":
    main()

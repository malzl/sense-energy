"""Why does the distribution of demand change so much at other clinical sites in cold weather? One row for each of the 77 sites:
change of the quantiles of the daily peak in extreme weather (Chronos-3 Base), measured reaction to cold and heat, heating,
size and use. Exploratory, 28 December 2026. The table of single sites stays in private/.

    python clinical_sites.py
"""

import numpy as np
import pandas as pd
from daily_quantiles import get
from full_distribution import subsets
from outside_range import frame, observed, panel, weather, windows
from scenario_base import PRIVATE, ROOT

from grid import P  # noqa: E402 isort: skip


def slopes(a, f):
    """Measured rise of daily mean and daily peak (% of mean demand) per deg C colder (November to March) and hotter (June to August)."""
    T, y = windows(a, weather("realised")["temp"]), observed(a)
    out = {}
    for name, months, sign in (("cold", (11, 12, 1, 2, 3), -1), ("heat", (6, 7, 8), 1)):
        for what, v in zip(("mean", "peak"), y, strict=False):
            k = np.isin(f["month"], months) & f["use"] & np.isfinite(v + T) & (f["lead"] == 0)
            d = pd.DataFrame(
                dict(
                    s=f["site"][k], c=(f["site"] * 1000000 + f["code"] % 1000000)[k], y=v[k], t=T[k]
                )
            )
            d[["y", "t"]] -= d.groupby("c")[["y", "t"]].transform("mean")
            g = d.assign(a=sign * d.y * d.t, b=d.t**2).groupby("s")[["a", "b"]].sum()
            out[f"{name}_{what}"] = (g.a / g.b).reindex(range(77))
    return pd.DataFrame(out)


def main():
    a = panel()
    f = frame(a)
    t = pd.DataFrame(
        dict(
            site=a["site"], group=a["service"], trust=a["trust"], scale=a["scale"], chp=a["chp"] > 0
        )
    )
    r = pd.read_csv(ROOT / "results/experiments/hospital_forecast_v2/roster.csv").set_index("site")
    t["type"] = r.site_use_type.reindex(t.site).to_numpy()
    now = get(a, "base", "issued")
    for name in ("w2010", "c2018", "s2026"):
        q = get(a, "base", name)
        v = (q - now)[..., 1, :]
        keep = next(k for season, kind, k in subsets(a, f, name) if kind == "extreme")
        keep = keep & np.isfinite(v[..., 0])
        for p in (0.5, 0.9, 0.99):
            j = int(np.abs(P - p).argmin())
            t[f"{name}_{100 * p:g}"] = np.where(keep, v[..., j], 0).sum((0, 2)) / np.maximum(
                keep.sum((0, 2)), 1
            )
        t[f"{name}_now99"] = np.where(keep, now[..., 1, 100] - now[..., 1, 51], 0).sum(
            (0, 2)
        ) / np.maximum(keep.sum((0, 2)), 1)
    t = t.join(slopes(a, f))
    e = [
        pd.read_parquet(ROOT / f"code/data/interim/eric_{y}_site.parquet").set_index("site_code")
        for y in ("2023_24", "2024_25", "2025_26")
    ]
    for c in (
        "elec_kwh",
        "gas_kwh",
        "fossil_heat_kwh",
        "hot_water_kwh",
        "steam_kwh",
        "oil_kwh",
        "gia_m2",
        "heat_pumps",
        "mean_build_year",
        "max_demand_kw",
    ):
        t[c] = np.nanmedian(
            np.stack([pd.to_numeric(x[c], errors="coerce").reindex(t.site).to_numpy() for x in e]),
            0,
        )
    t["eric_type"] = e[-1].site_type.reindex(t.site).to_numpy()
    t["heat_per_m2"] = t.fossil_heat_kwh / t.gia_m2
    t["elec_per_m2"] = t.elec_kwh / t.gia_m2
    y = a["y"][a["split"][0] : a["split"][-1]] / a["scale"]
    hour, wd = np.arange(len(y)) + a["split"][0], a["weekday"][a["split"][0] : a["split"][-1]]
    slot = a["slot"][hour]
    t["weekend"] = 100 * np.nanmean(y[wd >= 5], 0) / np.nanmean(y[wd < 5], 0)
    t["night"] = 100 * np.nanmean(y[(slot < 10)], 0) / np.nanmean(y[(slot >= 20) & (slot < 32)], 0)
    d = pd.read_parquet(ROOT / "code/data/interim/dec_sites.parquet")
    print([c for c in d.columns if "fuel" in c.lower() or "heat" in c.lower()])
    t.to_parquet(PRIVATE / "clinical_sites.parquet")
    pd.set_option("display.width", 250)
    num = t.select_dtypes("number").drop(columns=["group"])
    print(num.groupby(t.group).median().T.round(1).to_string())
    print(
        t[t.group.eq(2)]
        .groupby("type")[
            [
                "w2010_50",
                "w2010_99",
                "c2018_99",
                "s2026_99",
                "cold_mean",
                "cold_peak",
                "heat_per_m2",
                "elec_per_m2",
                "weekend",
                "night",
            ]
        ]
        .agg("median")
        .round(1)
        .assign(n=t[t.group.eq(2)].type.value_counts())
        .to_string()
    )


if __name__ == "__main__":
    main()

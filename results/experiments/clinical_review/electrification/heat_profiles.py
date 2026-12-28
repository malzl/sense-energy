"""Estimate a load shape from gas meters. All paths relative to repository root."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path("code/data")
H = Path("results/experiments/hospital_forecast_v2")


def eric(y):
    f = DATA / f"interim/eric_{y}_{str(y + 1)[-2:]}_site.parquet"
    return pd.read_parquet(f).drop_duplicates("site_code").set_index("site_code")


def temperatures(sites, utc):
    w = pd.read_parquet(
        DATA / "interim/weather_reanalysis.parquet", columns=["site_code", "datetime", "t2m"]
    )
    ts = {}
    for site, g in w[w.site_code.isin(sites)].groupby("site_code"):
        g = g.sort_values("datetime")
        t = g.datetime.to_numpy(dtype="datetime64[ns]").astype("int64")
        assert t.min() <= utc.min() and t.max() >= utc.max() and np.all(np.diff(t) == 3600 * 10**9)
        ts[site] = np.interp(utc, t, g.t2m.to_numpy() - 273.15)
    return ts


def gas_check():
    a = np.load(H / "panel.npz")
    wall = pd.to_datetime(a["wall"], unit="ns")
    gas = pd.read_parquet(DATA / "processed/gas/meter/wide_raw.parquet")
    si = pd.read_parquet(DATA / "processed/gas/meter/series_index.parquet").set_index("series_id")
    sites = si.site_code.reindex(gas.columns)
    ts = temperatures(sites.unique(), a["utc"])
    assert (gas.index.tz_localize(None) == wall).all()
    # Record labels in this panel are local clock times.
    days = wall[::48]
    e = eric(2024)
    fits = []
    for m, site in sites.items():
        if site not in ts or site not in e.index:
            continue
        x = gas[m].to_numpy(dtype=float).reshape(-1, 48)
        valid = np.isfinite(x).all(axis=1) & (x.min(axis=1) >= 0) & (x.sum(axis=1) > 0)
        train = valid & (days >= "2023-06") & (days < "2024-06")
        test = valid & (days >= "2024-06")
        if train.sum() < 150 or not np.isfinite(e.loc[site, "chp_units"]):
            continue
        g = x[train]
        h = np.maximum(15.5 - ts[site].reshape(-1, 48).mean(axis=1), 0)
        b, inter = np.polyfit(h[train], g.mean(axis=1), 1)
        if b <= 0:
            continue
        # Slot-specific share of the change in daily gas with daily heating degrees.
        slopes = np.polyfit(h[train], g, 1)[0].clip(min=0)
        base = np.clip(inter / g.mean(), 0, 1)
        fits.append(
            dict(
                site=site,
                chp=e.loc[site, "chp_units"] > 0,
                share=1 - base,
                shape=slopes / slopes.mean(),
                nt=train.sum(),
                nv=test.sum(),
                h=h[test],
                obs=x[test],
                temp=ts[site].reshape(-1, 48)[test],
            )
        )
    f = pd.DataFrame(fits)
    group = f[~f.chp].groupby("site")

    def aggregate(z):
        shape = np.median(
            np.stack([np.median(np.stack(g["shape"]), axis=0) for _, g in z.groupby("site")]),
            axis=0,
        )
        return shape / shape.mean()

    slope = aggregate(f[~f.chp])
    pd.DataFrame(dict(slot=np.arange(48), relative_slope=slope)).to_csv(
        HERE / "gas_shape.csv", index=False
    )
    print(
        "Non CHP sites",
        len(group),
        "meters",
        len(f[~f.chp]),
        "median flexible share",
        group.share.median().median(),
    )
    print("Profile range", slope.min(), slope.max(), slope.argmax())
    results = []
    for r in f.itertuples():
        if r.nv < 45:
            continue
        other = f[(~f.chp) & (f.site != r.site)]
        s = aggregate(other)
        q = other.groupby("site").share.median().median()
        t = np.maximum(15.5 - r.temp, 0)
        for key, z in [
            ("flat", np.ones_like(t)),
            ("degree hours", t),
            ("daily degree days", np.tile(r.h[:, None], (1, 48))),
            ("daily with gas profile", r.h[:, None] * s),
        ]:
            # Compare shapes at a fixed observed gas total. No test days in parameter estimates.
            pred = 1 - q + q * z / z.mean()
            obs = r.obs / r.obs.mean()
            results.append(
                dict(
                    site=r.site,
                    chp=r.chp,
                    method=key,
                    n=r.nv,
                    daily_mae=abs(obs.mean(axis=1) - pred.mean(axis=1)).mean(),
                    slot_mae=abs(obs - pred).mean(),
                    p99_ratio=np.quantile(pred, 0.99) / np.quantile(obs, 0.99),
                    max_ratio=pred.max() / obs.max(),
                )
            )
    d = pd.DataFrame(results)
    out = d.groupby(["chp", "method", "site"]).median().groupby(["chp", "method"]).median()
    out["n_sites"] = d.groupby(["chp", "method"]).site.nunique()
    out["n_meters"] = d.groupby(["chp", "method"]).size()
    out["median_weather_share_train"] = group.share.median().median()
    out["training_sites"] = len(group)
    out["training_meters"] = len(f[~f.chp])
    out.to_csv(HERE / "gas_validation.csv")
    print(out.iloc[:, :7].round(3).to_string())


if __name__ == "__main__":
    gas_check()

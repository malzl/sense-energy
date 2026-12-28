"""Freeze local forecasts at native 00 UTC vintages. No observed future weather."""

import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from grid import DATA, OUT, PANEL, PRIV, load, save


def roster(visit=False):
    return pd.read_csv(
        (PANEL.parent / "hospital_forecast/mobility" if visit else PANEL) / "roster.csv"
    )


def extra():
    import air
    import pollen
    from beds import link_roster

    d = pd.to_datetime(load("main")["wall"][::48])
    r = link_roster()
    air.DEST = PRIV / "air"
    fields = air.read(d, r)[0]
    fields.update(pollen.read(d, r)[0])
    x = pd.read_parquet(DATA / "interim/traffic_webtris_forecast_days.parquet")
    fields["vehicles"] = np.log1p(
        x.pivot(index="day", columns="site_code", values="vehicles")
        .reindex(index=d, columns=r.site)
        .to_numpy()
    )
    b = pd.read_parquet(DATA / "interim/kh03_quarterly_2024_26.parquet")
    b = b[b.sector == "Total"].copy()
    b["quarter_end"] = pd.to_datetime(b.quarter_end)
    dates = pd.read_csv(OUT / "beds_vintages.csv", parse_dates=["eligible_from", "quarter_end"])
    b = b.merge(dates[["eligible_from", "quarter_end"]], on="quarter_end")
    b["occupied_fraction"] = b.occupied / b.available.replace(0, np.nan)
    for k in ["available", "occupied_fraction"]:
        x = b.sort_values("quarter_end").drop_duplicates(["eligible_from", "ods_code"], keep="last")
        fields[k] = (
            x.pivot(index="eligible_from", columns="ods_code", values=k)
            .sort_index()
            .reindex(index=d, method="ffill")
            .reindex(columns=r.ods_code)
            .to_numpy()
        )
    print({k: int(np.isfinite(v).sum()) for k, v in fields.items()})
    save(PRIV / "local.npz", **{k: v.astype("f") for k, v in fields.items()})


def weather(ifs):
    d = pd.to_datetime(load("main")["wall"][::48])
    codes = pd.Index(pd.concat([roster().site, roster(True).site]).unique())
    outputs = {}
    if ifs:
        files = sorted((DATA / "external/weather/ifs_ens/sites").glob("*T00z.parquet"))
        files = [p for p in files if "20240306" <= p.name[:8] <= "20260508"]
        src = ds.dataset(files, format="parquet", schema=ds.dataset(files[-1]).schema)
    else:
        src = ds.dataset(DATA / "interim/forecast_tigge_ens.parquet")
    n, m = (9, 51) if ifs else (13, 11)
    names = ["t2m", "u10", "v10", "d2m", "tp"] + (["ssrd"] if ifs else ["ssr", "tcc", "sf"])
    for lo in range(0, len(d), 32):
        days = d[lo : lo + 32]
        if ifs and days[-1] < pd.Timestamp("2024-03-06"):
            continue
        take = ds.field("run_time").isin(days.tz_localize("UTC")) & ds.field("site_code").isin(
            codes
        )
        x = src.to_table(
            columns=["run_time", "step_hours", "member", "site_code"] + names, filter=take
        ).to_pandas()
        if not len(x):
            continue
        rows = (
            days.get_indexer(x.run_time.dt.tz_localize(None)),
            codes.get_indexer(x.site_code),
            x.step_hours.to_numpy(int) // 6,
            x.member.to_numpy(int),
        )
        assert min(map(min, rows)) >= 0 and (x.step_hours % 6 == 0).all()

        def var(k, days=days, rows=rows, x=x):
            z = np.full((len(days), len(codes), n, m), np.nan, "f")
            z[rows] = x[k]
            return z

        def inc(k):
            z = var(k)
            return np.maximum(np.diff(z, axis=2, prepend=np.zeros_like(z[:, :, :1])), 0)

        t = var("t2m") - 273.15
        td = var("d2m") - 273.15

        def e(u):
            return np.exp(17.625 * u / (243.04 + u))

        fields = dict(
            temp=t,
            humidity=np.clip(e(td) / e(t), 0, 1),
            wind=np.hypot(var("u10"), var("v10")),
            rain=inc("tp") * (1000 if ifs else 1),
        )
        if ifs:
            fields["sun"] = inc("ssrd") / 21600
        else:
            fields.update(net=inc("ssr") / 21600, cloud=var("tcc") / 100, snow=inc("sf"))
        for k, z in fields.items():

            def add(name, v, lo=lo, days=days):
                if name not in outputs:
                    outputs[name] = np.full((len(d), len(codes), n), np.nan, "f")
                outputs[name][lo : lo + len(days)] = v

            if not ifs:
                add(k, z[:, :, :, 0])
            ok = np.isfinite(z).all(axis=3)
            add(k + "_mean", np.where(ok, z.mean(3), np.nan))
            add(k + "_sd", np.where(ok, z.std(3), np.nan))
        if lo % 160 == 0:
            print("IFS" if ifs else "TIGGE", days[-1].date(), flush=True)
    for visit in [False, True]:
        j = codes.get_indexer(roster(visit).site)
        part = {k: v[:, j].copy() for k, v in outputs.items()}
        print(
            "IFS" if ifs else "TIGGE",
            visit,
            {
                k: int(np.isfinite(v).all(-1).sum())
                for k, v in part.items()
                if k in ["temp", "sun_mean"]
            },
        )
        save(PRIV / (("ifs" if ifs else "tigge") + ("_v" if visit else "") + ".npz"), **part)


if __name__ == "__main__":
    if sys.argv[1] == "local":
        extra()
    else:
        weather(sys.argv[1] == "ifs")

"""One-day V2 test sample and 00 UTC IFS ENS mean and control, in °C."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "results/experiments/hospital_forecast_v2"
DEST = ROOT / "results/experiments/hospital_weather_mc/chronos"
DATA = ROOT / "code/data/external/weather/ifs_ens/sites"
SEED = 413


def build():
    pa.set_cpu_count(2)
    c = (
        pd.read_parquet(SRC / "cases/d01.parquet")
        .query("eligible and split=='test'")
        .reset_index(drop=True)
    )
    dates = np.sort(c.loc[~c.clock_change, "day"].unique())
    assert len(dates) == 340
    dates = np.sort(np.random.default_rng(SEED).choice(dates, 40, replace=False))
    s = c[c.day.isin(dates) & c.observed.gt(0)]
    with np.load(SRC / "panel.npz") as f:
        utc = f["utc"]
    rows = []
    for _day, part in s.groupby("day", sort=True):
        run = part.issue.iloc[0].normalize().tz_localize("UTC")
        assert (part.issue == part.issue.iloc[0]).all()
        file = DATA / run.strftime("%Y%m%dT00z.parquet")
        d = pd.read_parquet(
            file,
            columns=["site_code", "run_time", "valid_time", "step_hours", "member", "grid", "t2m"],
            filters=[
                ("step_hours", ">=", 12),
                ("step_hours", "<=", 48),
                ("site_code", "in", part.site.tolist()),
            ],
        )
        assert (d.run_time == run).all() and (d.grid == "0p25").all()
        assert (
            (d.valid_time - d.run_time).dt.total_seconds() == d.step_hours.astype(int) * 3600
        ).all()
        v = d.set_index(["site_code", "step_hours", "member"]).t2m.unstack(["step_hours", "member"])
        keys = pd.MultiIndex.from_product([range(12, 49, 6), range(51)])
        temp = v.reindex(index=part.site, columns=keys).to_numpy(float).reshape(-1, 7, 51) - 273.15
        ts = utc[part["last"].to_numpy()[:, None] + np.arange(1, 64)]
        elapsed = (ts - run.value) / 3.6e12
        assert elapsed.min() >= 15.5 and elapsed.max() <= 47.5
        assert np.all(part["first"].to_numpy() == part["last"].to_numpy() + 16)
        lo = np.floor(elapsed / 6).astype(int) - 2
        frac = elapsed / 6 - lo - 2
        index = np.arange(len(part))[:, None]
        f = temp[index, lo] * (1 - frac[:, :, None]) + temp[index, lo + 1] * frac[:, :, None]
        usable = np.isfinite(f).all(axis=(1, 2))
        rows.append((part.index.to_numpy()[usable], f[usable]))
    ix = np.concatenate([x for x, _ in rows])
    f = np.concatenate([x for _, x in rows])
    assert np.all(np.diff(ix) > 0)
    with np.load(SRC / "inputs/temperature_test_d01.npz") as g:
        assert g["complete"][ix].all()
        old = g["future"][ix]
    print(
        "sample",
        len(s),
        "complete",
        len(ix),
        "sites",
        c.iloc[ix].j.nunique(),
        "dates",
        c.iloc[ix].day.nunique(),
        "scored",
        c.iloc[ix].observed.sum(),
    )
    for name, diff in [
        ("control - archived", f[:, :, 0] - old),
        ("mean - control", f.mean(2) - f[:, :, 0]),
    ]:
        z = diff[:, 15:]
        print(
            name,
            "MAE, RMS, abs p95",
            np.mean(abs(z)),
            np.mean(z**2) ** 0.5,
            np.quantile(abs(z), 0.95),
        )
    print("Mean member SD", f[:, 15:].std(2).mean())
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / "paths.npz").open("xb") as fh:
        np.savez(fh, ix=ix, control=f[:, :, 0].astype("float32"), mean=f.mean(2).astype("float32"))


if __name__ == "__main__":
    build()

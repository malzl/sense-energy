"""H1 forecast check: does Chronos-3 Large miss the evening hour that a clock change moves into
(or out of) darkness?

The model reads only past readings. After a clock change the operating schedule stays on the
local clock while the darkness moves by an hour, so the past weeks show lighting at the old
clock time. On the first scored weekday after each clock change of the test year (29 Oct 2025,
2 Apr 2026) the error of the median forecast one day ahead (reading minus forecast, % of the
site's mean training import) is averaged over the evening flip band (half-hours whose midpoint
moved across sunset + 30 min) and sign-aligned (+: the band became darker); the same band on the
other scored weekdays within five weeks of the change is subtracted. Trust bootstrap.

Writes results/experiments/drivers/rhythm/h1_forecast.csv.
"""

import sys

import common as c
import numpy as np
import pandas as pd

sys.path.insert(0, str(c.ROOT / "code/scripts/hospital_forecast"))
from design import load, positions  # noqa: E402

STUDY = c.ROOT / "results/experiments/hospital_forecast/main"


def main():
    _, keys, a = load("main")
    test = keys.loc[keys.split.eq("test")].reset_index(drop=True)
    with np.load(STUDY / "chronos3/native/d01/large_c32768.npz") as z:
        row, levels, forecast = z["row"], np.asarray(z["levels"], float), z["forecast"]
    med = forecast[:, :, int(np.argmin(np.abs(levels - 0.5)))]
    rows = test.iloc[row].reset_index(drop=True)
    target, valid = positions(rows)
    y = a["y"][target, rows.j.to_numpy()[:, None]]
    stamps = c.local_clock(pd.DatetimeIndex(pd.to_datetime(a["utc"], utc=True)))
    local = stamps[target.ravel()].to_numpy().reshape(target.shape)
    first = pd.Timestamp("2025-06-01")
    utc = pd.DatetimeIndex(pd.to_datetime(a["utc"], utc=True))
    train = c.local_clock(utc) < first
    scale = np.nanmean(np.where(train[:, None], a["y"], np.nan), axis=0)
    err = 100 * (y - med[:, : y.shape[1]]) / scale[rows.j.to_numpy()][:, None]
    err = np.where(valid & np.isfinite(y), err, np.nan)
    slot = pd.DatetimeIndex(local.ravel()).hour * 2 + pd.DatetimeIndex(local.ravel()).minute // 30
    slot = np.asarray(slot).reshape(local.shape)

    sites = c.site_table().set_index("site_code")
    hol = c.bank_holidays()
    out = []
    for change, kind in (("2025-10-26", "autumn"), ("2026-03-29", "spring")):
        ch = pd.Timestamp(change)
        days = rows.day
        near = (days - ch).dt.days.abs().le(35) & (days.dt.dayofweek < 5) & ~days.isin(hol)
        after_day = days[near & (days > ch)].min()
        for i in np.flatnonzero(near.to_numpy()):
            site = rows.site.iloc[i]
            if site not in sites.index:
                continue
            lat, lon = sites.loc[site, ["latitude", "longitude"]]
            before = pd.date_range(ch - pd.Timedelta(days=14), ch - pd.Timedelta(days=1))
            after = pd.date_range(ch + pd.Timedelta(days=1), ch + pd.Timedelta(days=14))
            sets = []
            for dd in (before, after):
                _, s = c.sun_times(dd, [lat], [lon])
                sets.append(float(np.mean(s[:, 0] + c.utc_offset_minutes(dd))) + 30)
            lo, hi = sorted(sets)
            mids = slot[i] * 30 + 15
            band = (mids >= lo) & (mids < hi)
            if not band.any():
                continue
            sign = 1 if sets[1] < sets[0] else -1  # darker after (autumn) -> +1
            out.append(
                dict(
                    kind=kind,
                    site_code=site,
                    trust=sites.loc[site, "trust"],
                    day=days.iloc[i],
                    after=bool(days.iloc[i] == after_day),
                    band_error=sign * np.nanmean(err[i][band]),
                    day_error=np.nanmean(err[i]),
                )
            )
    d = pd.DataFrame(out).dropna(subset=["band_error"])
    site = (
        d.groupby(["kind", "site_code", "trust", "after"]).band_error.mean().unstack("after")
    ).dropna()
    site.columns = ["other", "after"]
    site = site.reset_index()
    site["diff"] = site["after"] - site["other"]
    res = []
    for kind, g in [*site.groupby("kind"), ("both", site)]:
        s = g.groupby(["site_code", "trust"], as_index=False)[["diff", "after", "other"]].mean()
        lo_hi = c.trust_bootstrap(s, lambda x: [x["diff"].mean(), x["after"].mean()])
        res.append(
            dict(
                kind=kind,
                sites=len(s),
                diff=s["diff"].mean(),
                lo=lo_hi[0, 0],
                hi=lo_hi[1, 0],
                after=s["after"].mean(),
                after_lo=lo_hi[0, 1],
                after_hi=lo_hi[1, 1],
                other=s["other"].mean(),
            )
        )
    res = pd.DataFrame(res)
    res.to_csv(c.OUT / "h1_forecast.csv", index=False)
    print(res.round(2).to_string())


if __name__ == "__main__":
    main()

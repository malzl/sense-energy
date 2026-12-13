"""H4 Red-band dip and the forecasts.

Hypothesis (stated before the test): at the CHP sites that avoid the distribution red band
(16:00-19:00 on working days; earlier dispatch work), the Chronos-3 Large foundation model
(683 days of history) forecasts the 16:00-19:00 import of winter weekdays with a different
error from that at other sites. Two-sided; the expected sign is negative (the forecast smooths
the plant-made dip and comes out too high).

Rows: scored test rows of the native Chronos-3 Large archive (scheduled dates, leads 1 and 2).
Winter weekdays: November to February, Monday to Friday, no bank holiday, not 24 Dec - 2 Jan.
Error in a window: 100 x sum(reading - median) / sum(reading); above zero, the forecast was too
low. Window-specific error: error from 16:00 to 19:00 minus error from 07:00 to 16:00 the same
day (removes a level miss of the whole day). Each site gets one vote (mean over its days);
95% intervals from 3,999 draws of whole trusts.

Second confirmations: (a) lead 2; (b) the same contrast on weekdays from March to October;
(c) absolute error in the window; (d) other CHP sites (not red-band-avoiding) as a second
comparison group.

Writes h4_red_band_site_days.csv, h4_red_band_profiles.csv and the "h4_red_band" block of
summary.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import (  # noqa: E402
    classification,
    ensure_out,
    native_errors,
    trust_bootstrap,
    trust_of,
    update_summary,  # noqa: E402
)

WINTER = (11, 12, 1, 2)


def calendar(days: pd.Series) -> pd.DataFrame:
    from sense_energy.experiments.features import _holiday_set

    hol = set(pd.to_datetime(list(_holiday_set(range(2022, 2028)))))
    d = pd.DataFrame({"day": pd.to_datetime(days.unique())})
    xmas = ((d.day.dt.month == 12) & (d.day.dt.day >= 24)) | (
        (d.day.dt.month == 1) & (d.day.dt.day <= 2)
    )
    d["weekday"] = (d.day.dt.dayofweek < 5) & ~d.day.isin(hol) & ~xmas
    d["winter"] = d.day.dt.month.isin(WINTER)
    return d


def site_days(e: pd.DataFrame) -> pd.DataFrame:
    e = e.assign(
        eve=(e.hour >= 16) & (e.hour < 19),
        day_=(e.hour >= 7) & (e.hour < 16),
    )
    rows = []
    for name, m in (("eve", e.eve), ("day", e.day_), ("all", np.ones(len(e), bool))):
        g = (
            e[m]
            .groupby(["site", "day", "lead"])
            .agg(y=("y", "sum"), med=("med", "sum"), n=("y", "size"))
        )
        g["abs"] = (e[m].y - e[m].med).abs().groupby([e[m].site, e[m].day, e[m].lead]).sum()
        g.columns = [f"{c}_{name}" for c in g.columns]
        rows.append(g)
    g = pd.concat(rows, axis=1).reset_index()
    g = g[(g.n_eve >= 5) & (g.n_day >= 16) & (g.y_eve > 0) & (g.y_day > 0)]
    g["err_eve"] = 100 * (g.y_eve - g.med_eve) / g.y_eve
    g["err_day"] = 100 * (g.y_day - g.med_day) / g.y_day
    g["abs_eve"] = 100 * g.abs_eve / g.y_eve
    g["err_specific"] = g.err_eve - g.err_day
    return g


def profiles(e: pd.DataFrame, cal: pd.DataFrame, group: pd.Series) -> pd.DataFrame:
    """Mean reading and median forecast by local half-hour, scaled by each site-day's mean
    reading, for winter weekdays at lead 1."""
    e = e[e.lead == 1].merge(cal, on="day")
    e = e[e.weekday & e.winter]
    scale = e.groupby(["site", "day"]).y.transform("mean")
    e = e.assign(y_s=e.y / scale, f_s=e.med / scale, grp=e.site.map(group))
    e["hh"] = (e.hour * 2).round() / 2
    s = e.groupby(["grp", "site", "hh"])[["y_s", "f_s"]].mean().reset_index()
    return s.groupby(["grp", "hh"])[["y_s", "f_s"]].mean().reset_index()


def run() -> dict:
    out = ensure_out()
    cl = classification()
    rb = set(cl.index[cl.red_band_avoiding])
    chp = set(cl.index)
    e = pd.concat([native_errors(1), native_errors(2)], ignore_index=True)
    cal = calendar(e.day)
    g = site_days(e).merge(cal, on="day")
    g["group"] = np.select(
        [g.site.isin(rb), g.site.isin(chp)],
        ["red-band CHP", "other CHP"],
        default="no CHP",
    )
    g["trust"] = g.site.map(trust_of())
    g.drop(columns="trust").to_csv(out / "h4_red_band_site_days.csv", index=False)
    group = pd.Series(
        np.select(
            [g.site.drop_duplicates().isin(rb), g.site.drop_duplicates().isin(chp)],
            ["red-band CHP", "other CHP"],
            default="no CHP",
        ),
        index=g.site.drop_duplicates().to_numpy(),
    )
    prof = profiles(e, cal, group)
    prof.to_csv(out / "h4_red_band_profiles.csv", index=False)

    res = {"red_band_sites": int(g[g.group == "red-band CHP"].site.nunique())}
    res["other_chp_sites"] = int(g[g.group == "other CHP"].site.nunique())
    res["no_chp_sites"] = int(g[g.group == "no CHP"].site.nunique())

    def contrast(sub, col, a="red-band CHP", b="no CHP"):
        s = sub.groupby("site").agg(v=(col, "mean"), group=("group", "first"))
        s["trust"] = s.index.map(trust_of())

        def mean(f, grp):
            return f.loc[f.group == grp, "v"].mean()

        return {
            "a": trust_bootstrap(s, lambda f: mean(f, a)),
            "b": trust_bootstrap(s, lambda f: mean(f, b)),
            "a_minus_b": trust_bootstrap(s, lambda f: mean(f, a) - mean(f, b)),
        }

    for lead in (1, 2):
        for season, m in (("winter", True), ("other", False)):
            sub = g[(g.lead == lead) & g.weekday & (g.winter == m)]
            key = f"lead{lead}_{season}"
            res[f"{key}_dates"] = int(sub.day.nunique())
            res[f"{key}_site_days_red_band"] = int((sub.group == "red-band CHP").sum())
            for col in ("err_eve", "err_specific", "abs_eve"):
                res[f"{key}_{col}"] = contrast(sub, col)
            res[f"{key}_err_specific_vs_other_chp"] = contrast(sub, "err_specific", b="other CHP")
    update_summary("h4_red_band", res)
    for k, v in res.items():
        print(k, v)
    return res


if __name__ == "__main__":
    run()

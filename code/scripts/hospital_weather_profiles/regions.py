"""Weekday demand in the North West against the Midlands and south of England, by service group.

All northern study sites are in the North West. Only two southern sites are acute, so the south
(East of England, London, South East, South West) and the Midlands form one group. Two tables for Fig. 5e,f: the mean weekday profile, and daily demand
by daily mean temperature (ERA5) in 3 degree bins, so that regions are compared at equal
temperature. Sites have equal weights. Regions hold few trusts, so the comparison is descriptive.
"""

import numpy as np
import pandas as pd
from profiles import HOME, MIN_DAYS, MIN_SHARE, demand, load, roster, weather

REGION = {"NORTH WEST": "North", "MIDLANDS": "Midlands"}
ORDER = ["North West", "Midlands and south"]
SERVICE = {0: "Acute", 1: "Other inpatient", 2: "Other clinical"}
EDGES = np.arange(-1.5, 26, 3.0)


def main():
    a = load("main")
    r = pd.read_csv(HOME.parents[4] / "hospital_forecast_v2/roster.csv").sort_values("j")
    assert r.site.tolist() == roster()
    region = np.array(
        [REGION.get(s.replace(" COMMISSIONING REGION", ""), "South") for s in r.region]
    )
    region = np.where(region == "North", *ORDER)
    trust, chp = r.trust.to_numpy(), np.asarray(a["chp"])[:77]
    dates, y, service = demand()
    p = 100 * y / np.nanmean(y, (0, 1))
    t = weather(roster())["temperature"].reindex(dates).to_numpy()
    day, profile = p.mean(1), np.nanmean(p, 0)
    ok = np.isfinite(day)
    cell = np.digitize(t, EDGES) - 1
    mid = (EDGES[:-1] + EDGES[1:]) / 2
    curve = np.full((len(mid), 77), np.nan)
    for i in range(len(mid)):
        m = ok & (cell == i)
        curve[i] = np.where(m.sum(0) >= MIN_DAYS, np.nanmean(np.where(m, day, np.nan), 0), np.nan)
    slope = np.array(
        [
            np.polyfit(t[k, j], day[k, j], 1)[0]
            for j in range(77)
            for k in [ok[:, j] & (t[:, j] < 12)]
        ]
    )
    rows, bins = [], []
    for s, name in SERVICE.items():
        for g in ORDER:
            m = (service == s) & (region == g)
            if not m.any():
                continue
            x = profile[:, m]
            print(
                name,
                g,
                "sites",
                m.sum(),
                "trusts",
                len(set(trust[m])),
                "CHP yes/no/unknown",
                [(np.nan_to_num(chp[m].astype(float), nan=-1) == v).sum() for v in (1, 0, -1)],
                "peak",
                round(x.mean(1).max(), 1),
                "at",
                x.mean(1).argmax() / 2,
                "night 0-5",
                x[:10].mean().round(1),
                "slope below 12 C, points per C",
                np.median(slope[m]).round(2),
                np.round(np.percentile(slope[m], [0, 100]), 2),
                "mean temperature",
                np.nanmean(t[:, m]).round(1),
            )
            base = dict(service=name, region=g, sites=int(m.sum()), trusts=len(set(trust[m])))
            rows += [
                base
                | dict(
                    slot=h,
                    mean=x[h].mean(),
                    low=np.percentile(x[h], 25),
                    high=np.percentile(x[h], 75),
                )
                for h in range(48)
            ]
            for i, c in enumerate(mid):
                v = curve[i, m]
                if np.isfinite(v).mean() >= MIN_SHARE:
                    bins.append(
                        base
                        | dict(
                            temperature=c,
                            mean=np.nanmean(v),
                            low=np.nanpercentile(v, 25),
                            high=np.nanpercentile(v, 75),
                        )
                    )
    pd.DataFrame(rows).to_csv(HOME / "data/region_profiles.csv", index=False, float_format="%.6g")
    pd.DataFrame(bins).to_csv(
        HOME / "data/region_temperature.csv", index=False, float_format="%.6g"
    )
    print(
        pd.DataFrame(bins)
        .pivot_table(index=["service", "region"], columns="temperature", values="mean")
        .round(0)
        .to_string()
    )


if __name__ == "__main__":
    main()

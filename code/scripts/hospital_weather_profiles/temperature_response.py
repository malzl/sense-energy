"""Weekday demand at selected times of day by realised temperature (Fig. 5e).

The groups of days are the same as in profiles.py, but half a standard deviation wide, so that the
shape between the groups of Fig. 5a is visible. Demand is the half-hour that starts at the given
time, in % of the mean demand of the site on ordinary weekdays. Sites have equal weights. A point
needs three or more days at 80% or more of the sites. Intervals: 1,999 draws of exponential weights
on 14-day blocks shared by all sites, as in adjusted.py.

    all days     mean demand by group
    same month   regression per site and time of day: groups plus month-by-year terms. The values
                 are shown at the level of days near the mean temperature.
    same sites   all days, only sites that have every group of the curve (check)

temperature_response_contrasts.csv holds differences between two groups with paired intervals.
"""

import warnings

import numpy as np
import pandas as pd
from profiles import GROUPS, HOME, MIN_DAYS, MIN_SHARE, demand, roster, weather

HOURS = (6, 8, 9, 10, 11, 12, 15, 18)
STEP, EDGE = 0.5, 3.0
DRAWS = 1999
CONTRASTS = ((-2, 0), (-2, 1), (0, 1), (2, 0), (2, 1), (2, 0.5))

np.seterr(all="ignore")
warnings.filterwarnings("ignore", category=RuntimeWarning)


def main():
    dates, y, service = demand()
    t = weather(roster())["temperature"].reindex(dates).to_numpy()
    share = 100 * y / np.nanmean(y, (0, 1))
    z = STEP * np.rint((t - np.nanmean(t, 0)) / np.nanstd(t, 0) / STEP)
    z = np.where(np.isfinite(y[:, 0]), z, np.nan)
    levels = np.arange(-EDGE, EDGE + STEP / 2, STEP)
    count = np.stack([(z == k).sum(0) for k in levels])  # level, site
    block = np.arange(len(dates)) // 14
    w = np.random.default_rng(20261222).exponential(size=(DRAWS, block.max() + 1))
    month = (dates.year * 12 + dates.month).to_numpy()
    season = (month[:, None] == np.unique(month)[None]).astype(float)
    rows, differences = [], []
    for hour in HOURS:
        v = share[:, 2 * hour]
        shape = (len(levels), 77)
        est = {k: np.full(shape, np.nan) for k in ("all days", "same month")}
        draw = {k: np.full((DRAWS, *shape), np.nan) for k in est}
        for j in range(77):
            ok = np.isfinite(v[:, j])
            d = (z[:, j, None] == levels).astype(float)
            total = np.zeros((block.max() + 1, len(levels)))
            n = np.zeros_like(total)
            np.add.at(total, block[ok], d[ok] * v[ok, j, None])
            np.add.at(n, block[ok], d[ok])
            est["all days"][:, j] = total.sum(0) / n.sum(0)
            draw["all days"][:, :, j] = (w @ total) / (w @ n)
            near = levels == 0
            keep = ~near & (count[:, j] >= MIN_DAYS)
            use = ok & np.isin(z[:, j], levels[keep | near])
            x = np.column_stack([d[:, keep], season])[use]
            some = np.abs(x).sum(0) > 0
            x, target = x[:, some], v[use, j]
            b = np.linalg.lstsq(x, target, rcond=None)[0]
            m = keep.sum()
            h = np.linalg.pinv(x.T @ x)[:m]
            s = np.zeros((block.max() + 1, x.shape[1]))
            np.add.at(s, block[use], x * (target - x @ b)[:, None])
            base = est["all days"][near, j]
            est["same month"][keep, j] = base + b[:m]
            est["same month"][near, j] = base
            draw["same month"][:, keep, j] = base + b[:m] + (w - 1) @ s @ h.T
            draw["same month"][:, near, j] = base
        for k in est:
            est[k][count < MIN_DAYS] = np.nan
            draw[k][:, count < MIN_DAYS] = np.nan
        for g, members in GROUPS.items():
            i = np.isin(service, members)
            shown = np.isfinite(est["all days"][:, i]).mean(1) >= MIN_SHARE
            every = i & np.isfinite(est["all days"][shown]).all(0)
            for how, part in (("all days", i), ("same month", i), ("same sites", every)):
                source = "all days" if how == "same sites" else how
                e = np.nanmean(est[source][:, part], 1)
                q = np.nanmean(draw[source][:, :, part], 2)
                lo, hi = np.nanpercentile(q, [2.5, 97.5], axis=0)
                inner = shown & (np.abs(levels) <= 2)  # range of the figure
                best = levels[inner][np.nanargmin(q[:, inner], 1)]
                for a, b in CONTRASTS:
                    ia, ib = np.searchsorted(levels, (a, b))
                    limits = np.percentile(q[:, ia] - q[:, ib], [2.5, 97.5])
                    differences.append(
                        dict(
                            group=g,
                            days=how,
                            hour=hour,
                            sd=a,
                            reference=b,
                            difference_pp=e[ia] - e[ib],
                            lo95=limits[0],
                            hi95=limits[1],
                        )
                    )
                for c, k in enumerate(levels):
                    if shown[c]:
                        rows.append(
                            dict(
                                group=g,
                                days=how,
                                hour=hour,
                                sd=k,
                                mean=e[c],
                                lo95=lo[c],
                                hi95=hi[c],
                                sites=int(np.isfinite(est[source][c, part]).sum()),
                                site_days=int(count[c, part].sum()),
                                celsius=np.nanmean(t, 0)[part].mean()
                                + k * np.nanstd(t, 0)[part].mean(),
                                lowest_lo95=np.percentile(best, 2.5),
                                lowest_hi95=np.percentile(best, 97.5),
                            )
                        )
    d = pd.DataFrame(rows)
    c = pd.DataFrame(differences)
    d.to_csv(HOME / "data/temperature_response.csv", index=False, float_format="%.6g")
    c.to_csv(HOME / "data/temperature_response_contrasts.csv", index=False, float_format="%.6g")
    return d, c


if __name__ == "__main__":
    d, c = main()
    pd.set_option("display.width", 220)
    for how in ("all days", "same month", "same sites"):
        print(how)
        q = d[d.days.eq(how)]
        print(q.pivot(index=["group", "hour"], columns="sd", values="mean").round(1).to_string())
    q = d[d.sd.eq(0) & d.days.ne("same sites")]
    q = q.assign(lowest=q.lowest_lo95.astype(str) + " to " + q.lowest_hi95.astype(str))
    print(q.pivot(index=["group", "hour"], columns="days", values="lowest").to_string())
    c["text"] = [
        f"{x:.1f} [{lo:.1f}, {hi:.1f}]"
        for x, lo, hi in zip(c.difference_pp, c.lo95, c.hi95, strict=True)
    ]
    c["pair"] = c.sd.astype(str) + " - " + c.reference.astype(str)
    c = c[c.days.ne("same sites")]
    print(c.pivot(index=["days", "group", "hour"], columns="pair", values="text").to_string())

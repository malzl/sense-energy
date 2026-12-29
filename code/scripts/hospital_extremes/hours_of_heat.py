"""Change in grid demand on the hottest and coldest days of a season by hour of the day (meter readings).

    python hours_of_heat.py      writes scenarios/hours_of_heat.csv (groups only)
Five hottest dates of June to August and five coldest dates of December to February against other days of the same month and
type of day at the same site, as in readings_only.py. The same sites at all hours. Independent exponential weights for trusts.
"""

import numpy as np
import pandas as pd
from readings_only import load
from scenario_base import HOME, PRIVATE, four

GROUPS = ["Acute, without CHP", "Acute, with CHP", "Other inpatient", "Other clinical"]
WINDOWS = {
    "night 01:00 to 05:00": slice(2, 10),
    "afternoon 13:00 to 18:00": slice(26, 36),
    "all day": slice(0, 48),
}


def main():
    a, day, use, _, T, y, _, code = load()
    c, g4 = pd.read_parquet(PRIVATE / "clinical_sites.parquet"), four(a)
    warm, level = np.nanmean(T.mean(1), 1), np.nanmean(y[use].mean(1), 0)

    def change(v, months, sign):
        got = []
        season = (
            np.where(day.month == 12, day.year + 1, day.year)
            if 12 in months
            else np.asarray(day.year)
        )
        for s in np.unique(season):
            k = np.flatnonzero(use & np.isin(day.month, months) & (season == s))
            if len(k) < 60:
                continue
            pick = k[np.argsort(sign * warm[k])[:5]]
            rest = np.setdiff1d(k, pick)
            for i in pick:
                r = rest[code[rest] == code[i]]
                got.append(
                    np.where(np.isfinite(v[r]).sum(0) >= 2, v[i] - np.nanmean(v[r], 0), np.nan)
                )
        got = np.array(got)
        return np.where(np.isfinite(got).sum(0) >= 8, np.nanmean(got, 0), np.nan)

    trust = pd.factorize(c.trust)[0]
    w = np.vstack(
        [
            np.ones(trust.max() + 1),
            np.random.default_rng(1).exponential(size=(3999, trust.max() + 1)),
        ]
    )[:, trust]
    out = []
    for side, months, sign in (("heat", (6, 7, 8), -1), ("cold", (12, 1, 2), 1)):
        parts = {f"{h:02d}": slice(2 * h, 2 * h + 2) for h in range(24)} | WINDOWS
        # the same sites at all hours: eight or more of the dates with a value at each hour
        complete = np.all(
            [np.isfinite(change(y[:, h].mean(1), months, sign)) for h in parts.values()], axis=0
        )
        for name, h in parts.items():
            v = np.where(complete, 100 * change(y[:, h].mean(1), months, sign) / level, np.nan)
            for k, group in enumerate(GROUPS):
                i = (g4 == k) & np.isfinite(v)
                r = (w[:, i] / w[:, i].sum(1, keepdims=True)) @ v[i]
                lo, hi = np.percentile(r[1:], [2.5, 97.5])
                out.append(
                    dict(
                        side=side,
                        hours=name,
                        group=group,
                        sites=i.sum(),
                        trusts=len(set(trust[i])),
                        change=r[0],
                        lo=lo,
                        hi=hi,
                        above5=(v[i] > 5).sum(),
                    )
                )
    t = pd.DataFrame(out)
    t.to_csv(HOME / "hours_of_heat.csv", index=False, float_format="%.4g")
    print(t[t.hours.isin(WINDOWS)].round(1).to_string())


if __name__ == "__main__":
    main()

"""Do the sites in London react less to cold, as four of the six models suggest? Compares the cold in the past events and the measured
rise of demand per degree (same site, month and kind of day, November to March of the test period). Exploratory, 27 December 2026.

    python london_winter.py        prints the comparison; nothing is written because London has only four sites
"""

import numpy as np
import pandas as pd
from outside_range import frame, observed, panel, weather, windows
from scenario_base import ROOT

a = panel()
f, g3 = frame(a), a["service"]
names = (
    pd.read_csv(ROOT / "results/experiments/hospital_forecast_v2/roster.csv")
    .set_index("site")
    .region.reindex(a["site"])
    .str.upper()
)
lon = names.str.startswith("LONDON").to_numpy()
non = ~lon & (g3 != 0)
T0 = windows(a, weather("issued")["temp"])
Tr = windows(a, weather("realised")["temp"])
y = observed(a)[0]
for n, mon in (("w2010", (12, 1, 2)), ("c2018", (2, 3))):
    T1 = windows(a, weather(n)["temp"])
    ins = np.isin(f["month"], mon) & np.isfinite(T1)
    cut = np.nanquantile(
        np.where(ins, T1, np.nan).transpose(1, 0, 2).reshape(77, -1), 0.05, axis=1
    )[None, :, None]
    e = ins & (cut > T1)

    def m(v, s):
        return np.nanmean(np.where(e, v, np.nan)[:, s])  # noqa: B023

    print(
        n,
        "coldest days: London",
        round(m(T1, lon), 1),
        "others",
        round(m(T1, ~lon), 1),
        "| change against test weather: London",
        round(m(T1 - T0, lon), 1),
        "others",
        round(m(T1 - T0, ~lon), 1),
    )
# measured: % of mean demand per degree colder, within site, kind of day and month, winter days without holidays
cell = f["site"] * 100000 + f["code"] % 100000
k = (
    np.isin(f["month"], (11, 12, 1, 2, 3))
    & f["use"]
    & np.isfinite(y)
    & np.isfinite(Tr)
    & (f["lead"] == 0)
)
d = pd.DataFrame(dict(s=f["site"][k], c=cell[k], y=y[k], t=Tr[k]))
d[["y", "t"]] -= d.groupby("c")[["y", "t"]].transform("mean")
b = d.groupby("s").apply(lambda q: -(q.y * q.t).sum() / (q.t**2).sum())
grp = pd.Series(g3, index=range(77))
L = pd.Series(lon, index=range(77))
print(
    "measured rise per degree colder: London",
    b[L].round(2).tolist(),
    "| same groups elsewhere: median by group",
    b[~L].groupby(grp[~L]).median().round(2).to_dict(),
)
r = b.rank(pct=True)
print("rank of the London sites among 77 (0 = weakest)", r[L].round(2).tolist())
base = pd.Series(
    np.nanmean(np.where(np.isin(f["month"], (12, 1, 2)), y, np.nan), (0, 2))
    - np.nanmean(np.where(np.isin(f["month"], (5, 9)), y, np.nan), (0, 2))
)
print(
    "winter minus May/September level: London",
    base[L].round(0).tolist(),
    "others median",
    round(base[~L].median(), 1),
)

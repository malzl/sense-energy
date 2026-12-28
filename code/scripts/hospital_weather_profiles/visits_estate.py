"""Do busier hospitals use more electricity? Visits (2024) and the 2024/25 estates return, across England.

Areas where every estates site inside the boundary reports electricity and floor area. Visits: mean of
ordinary weekdays, January to November. Elasticity: % more electricity for 1% more visits, trusts reweighted.
"""

import numpy as np
import pandas as pd
from estate_efficiency import ci, save, weights, wls
from visit_areas import EXPLORE_DATA as OUT
from visit_areas import areas, source

a = areas()
c = source()[0][a.index]
d = c.index
a["weekday"] = c[(d.month < 12) & (d.dayofweek < 5)].mean()
a["weekend"] = 100 * c[(d.month < 12) & (d.dayofweek >= 5)].mean() / a.weekday
a["far"] = a["tra_n20000"] + a["tra_n50000"] + a["tra_n100000"] + a["tra_ntourist"]
full = a[a.days.eq(366) & a.median_visits.ge(50)]
s = full[full.complete.fillna(False).astype(bool) & full.kind.notna()].copy()
s["y"] = s.kwh / s.gia
s = s[s.y.between(10, 500)]
print("areas", len(s), "trusts", s.trust_code.nunique(), s.kind.value_counts().to_dict())
W = weights(s.trust_code)
lv, lg, le = np.log(s.weekday.to_numpy()), np.log(s.gia.to_numpy()), np.log(s.kwh.to_numpy())
k = pd.get_dummies(s.kind).to_numpy(float)
chp = s.chp_elec_output_kwh.fillna(0).gt(0).to_numpy(float)
one = np.ones((len(s), 1))
rows = []
for label, X in (
    ("visits alone", one),
    ("same floor area", np.c_[one, lg]),
    ("same floor area, type and CHP", np.c_[k, lg, lg**2, chp]),
):
    rows.append(dict(model=label, areas=len(s), **ci(wls(np.c_[lv, X], le, W))))
    r = le - X @ np.linalg.lstsq(X, le, rcond=None)[0]
    r2 = (
        1
        - (
            (r - (v := lv - X @ np.linalg.lstsq(X, lv, rcond=None)[0]) * (v @ r) / (v @ v)) ** 2
        ).sum()
        / (r**2).sum()
    )
    rows[-1]["share_of_rest_explained_pct"] = 100 * r2
for kind in ("acute", "community", "mental health", "non-inpatient"):
    m = s.kind.eq(kind).to_numpy()
    if m.sum() >= 20:
        rows.append(
            dict(
                model=f"{kind}, same floor area",
                areas=int(m.sum()),
                **ci(wls(np.c_[lv, one, lg][m], le[m], W[:, m])),
            )
        )
save(rows, "visits_electricity")
X = np.c_[k, lg, lg**2, chp]
res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]  # noqa: E731
pd.DataFrame(
    dict(
        kind=s.kind.to_numpy(),
        visits=s.weekday.round(-1).to_numpy(),
        gwh=(s.kwh / 1e6).round(2).to_numpy(),
        visits_pct=100 * np.expm1(res(lv)),
        electricity_pct=100 * np.expm1(res(le)),
    )
).to_csv(OUT / "private_visits_electricity_points.csv", index=False)

full = full.copy()
full["London"] = full.region.str.startswith("LONDON")
north = full.region.str.contains("NORTH")
south = full.region.str.contains("SOUTH|EAST OF")
rows = []
for metric in ("weekend", "far"):
    v = full[metric].to_numpy(float)
    kinds = pd.get_dummies(full.kind.fillna("other")).to_numpy(float)
    for name, z, use in (
        ("London", full.London, full.London | True),
        ("North", north, (north | south) & ~full.London),
    ):
        m = use.to_numpy()
        w = weights(full.trust_code.fillna(pd.Series(full.index.astype(str), full.index))[m])
        rows.append(
            dict(
                metric=metric,
                comparison=name,
                areas=int(z[m].sum()),
                others=int((~z[m]).sum()),
                mean=v[m][z[m].to_numpy()].mean(),
                other_mean=v[m][~z[m].to_numpy()].mean(),
                **ci(wls(np.c_[z[m].to_numpy(float), kinds[m]], v[m], w)),
            )
        )
save(rows, "visits_places")

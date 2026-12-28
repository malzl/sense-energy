"""Figure 7c: annual electricity use against weekday visits across NHS areas, in groups of areas.

Visits: mean of ordinary weekdays, January to November 2024 (December counts jump for the whole supplier).
Electricity: use from the grid and from CHP, minus exports, all estates sites inside the area; every one of them must
report electricity and floor area. Controls: type of the largest site, floor area (log, log squared), CHP.
Groups: eight equal groups by visits (all areas), or by visits after the controls (similar areas). Only group means leave
this script, because the annual electricity use of a single hospital is public and would reveal its visits.
"""

from zipfile import ZipFile

import geopandas as gp
import numpy as np
import pandas as pd
from estate_efficiency import ci, save, weights, wls
from visit_areas import EXPLORE_DATA, INTERIM, TYPES, ZIP, areas, source, table
from visits_national import holidays

GROUPS = 8


def electricity(year, index):
    with ZipFile(ZIP) as z:
        ids = table(z, "ec_nhs_ids")
    poly = gp.read_file("zip://" + str(ZIP) + "!nhs_polygons_2026_04_04.gpkg").merge(
        ids, left_on="MERGED_POLY_ID", right_on="merged_poly_id", validate="1:1"
    )
    poly = poly.to_crs(27700).set_index("fid").sort_index()
    e = pd.read_parquet(INTERIM / f"eric_{year}_site.parquet")
    e = e[e.latitude.notna()]
    j = gp.sjoin(
        gp.GeoDataFrame(e, geometry=gp.points_from_xy(e.longitude, e.latitude), crs=4326).to_crs(
            27700
        ),
        poly[["geometry"]],
        predicate="within",
    )
    fid = "fid" if "fid" in j else "index_right"
    j["kwh"] = j.elec_kwh + j.chp_elec_output_kwh.fillna(0) - j.exported_elec_kwh.fillna(0)
    g = j.groupby(fid)
    out = pd.DataFrame(
        {
            "kwh": g.kwh.sum(min_count=1),
            "gia": g.gia_m2.sum(min_count=1),
            "sites": g.size(),
            "chp": g.chp_elec_output_kwh.sum() > 0,
            "complete": g.apply(lambda s: bool((s.kwh.gt(0) & s.gia_m2.gt(0)).all())),
        }
    )
    big = j.sort_values("gia_m2", ascending=False).drop_duplicates(fid).set_index(fid)
    out["kind"], out["trust"] = big.site_type.map(TYPES), big.trust_code
    return out.reindex(index)


def sample(year):
    a = areas()
    c = source()[0][a.index]
    d = c.index
    visits = c[(d.month < 12) & (d.dayofweek < 5) & ~holidays(d)].mean()
    use = a.index[a.days.eq(366) & a.median_visits.ge(50)]
    s = electricity(year, use)
    s["visits"] = visits
    s = s[s.complete.fillna(False).astype(bool) & s.kind.notna()]
    return s[(s.kwh / s.gia).between(10, 500)]


def parts(s):
    lv, lg, le = (np.log(s[k].to_numpy(float)) for k in ("visits", "gia", "kwh"))
    lg = lg - lg.mean()
    X = np.c_[pd.get_dummies(s.kind).to_numpy(float), lg, lg**2, s.chp.astype(float)]
    return lv, le, {"all": np.ones((len(s), 1)), "similar": X}


rows, groups = [], []
for year in ("2024_25", "2025_26"):
    s = sample(year)
    lv, le, design = parts(s)
    W = weights(s.trust)
    single = s.sites.eq(1).to_numpy()
    print(
        year,
        len(s),
        "areas",
        s.trust.nunique(),
        "trusts",
        s.kind.value_counts().to_dict(),
        "single-site areas",
        single.sum(),
    )
    for name, X in design.items():
        b = wls(np.c_[lv, X], le, W)
        rows.append(
            dict(
                year=year,
                sample=name,
                areas=len(s),
                elasticity=b[0],
                **{"twice_" + k: v for k, v in ci(100 * (2.0**b - 1)).items()},
            )
        )
        r = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]  # noqa: B023, E731
        e = r(le) - b[0] * r(lv)
        for label, keep in (
            ("without the 5% largest residuals", np.abs(e) <= np.quantile(np.abs(e), 0.95)),
            ("areas with one estates site", single),
        ):
            q = wls(np.c_[lv, X][keep], le[keep], W[:, keep])
            rows.append(
                dict(
                    year=year,
                    sample=f"{name}, {label}",
                    areas=int(keep.sum()),
                    elasticity=q[0],
                    **{"twice_" + k: v for k, v in ci(100 * (2.0**q - 1)).items()},
                )
            )
        if year == "2024_25":
            x, y = r(lv), r(le)
            g = pd.qcut(x, GROUPS, labels=False)
            for k in range(GROUPS):
                m = g == k
                assert s.trust[m].nunique() >= 5 and m.sum() >= 20
                mean = (W[:, m] @ y[m]) / W[:, m].sum(1)
                groups.append(
                    dict(
                        sample=name,
                        group=k + 1,
                        areas=int(m.sum()),
                        trusts=s.trust[m].nunique(),
                        visits=np.exp(x[m].mean()),
                        **{a: np.exp(b) for a, b in ci(mean).items()},
                    )
                )
save(rows, "visits_hospitals")
save(groups, "visits_hospital_groups")
assert EXPLORE_DATA.exists()

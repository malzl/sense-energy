"""What the places around NHS hospitals are like: deprivation, census and fuel poverty, joined on this machine only.

    python neighbourhood.py areas     one table of all LSOAs 2021 in England
    python neighbourhood.py sites     own LSOA and surroundings of every site (private)
    python neighbourhood.py kriging   area-to-point kriging: value at the site and around it, with its uncertainty
    python neighbourhood.py compare   how different is the own LSOA from the surroundings? (groups only)

Surroundings: all LSOAs whose population weighted centroid is within 2, 5 or 10 km (nearest LSOA if there is none), and an
exponential kernel (3 km, up to 15 km). Shares are sums of people (households) divided by sums of people (households).

Area-to-point kriging. An LSOA value is the average of a smooth surface over the LSOA (12 points in the area, more weight
near the population weighted centroid) plus a part that belongs to this LSOA alone. The covariance of the surface
(exponential) is fitted to the LSOA values by restricted likelihood in 50 random clusters of 80 neighbouring LSOAs, one
range and share for urban and one for rural areas, with a mean and a variance per cluster. So the fitted covariance is that
of points, not of areas. Each site then uses its 60 nearest LSOAs.
"""

import io
import sys
import zipfile

import numpy as np
import pandas as pd
from base import EXTERNAL, HOME, OUT, PRIVATE, YEARS, metric, sites
from scipy.optimize import minimize
from scipy.spatial import cKDTree

AREAS = EXTERNAL / "lsoa21_places/lsoa21_places.parquet"
RADII = (2, 5, 10)
SHARES = {  # name: (numerator columns, denominator)
    "age65": ("a65", "people"),
    "age75": ("a75", "people"),
    "bad_health": ("bad", "people_health"),
    "no_central_heating": ("noheat", "homes_heat"),
    "gas_heating": ("gas", "homes_heat"),
    "overcrowded": ("crowded", "homes_rooms"),
    "social_rent": ("social", "homes_tenure"),
    "fuel_poverty": ("fuelpoor", "homes_fuel"),
}
MEANS = ("imd", "income", "health", "living", "indoors")
KRIGED = ("imd", "fuel_poverty", "age75")


def census(table):
    z = zipfile.ZipFile(EXTERNAL / f"census2021_lsoa/ts{table}/census2021-ts{table}.zip")
    d = pd.read_csv(io.BytesIO(z.read(f"census2021-ts{table}-lsoa.csv"))).set_index(
        "geography code"
    )
    d.columns = d.columns.str.split(": ").str[-1]
    return d


def areas():
    i = pd.read_csv(
        EXTERNAL / "iod2025/File_7_IoD2025_All_Ranks_Scores_Deciles_Population_Denominators.csv"
    )
    i = i.set_index("LSOA code (2021)")
    pick = lambda s: i[next(c for c in i if c.startswith(s))]  # noqa: E731
    d = pd.DataFrame(
        dict(
            imd=pick("Index of Multiple Deprivation (IMD) Score"),
            income=pick("Income Score"),
            health=pick("Health Deprivation and Disability Score"),
            living=pick("Living Environment Score"),
            indoors=pick("Indoors Sub-domain Score"),
            population=pick("Total population"),
        )
    )
    a = census("007a").reindex(d.index)
    old = ["Aged 75 to 79 years", "Aged 80 to 84 years", "Aged 85 years and over"]
    d["people"], d["a75"] = a["Total"], a[old].sum(axis=1)
    d["a65"] = d.a75 + a[["Aged 65 to 69 years", "Aged 70 to 74 years"]].sum(axis=1)
    h = census("037").reindex(d.index)
    d["people_health"], d["bad"] = h["All usual residents"], h["Bad health"] + h["Very bad health"]
    c = census("046").reindex(d.index)
    d["homes_heat"], d["noheat"], d["gas"] = (
        c["All households"],
        c["No central heating"],
        c["Mains gas only"],
    )
    o = census("052").reindex(d.index)
    d["homes_rooms"], d["crowded"] = o["All households"], o["-1"] + o["-2 or less"]
    t = census("054").reindex(d.index)
    d["homes_tenure"], d["social"] = t["All households"], t["Social rented"]
    f = pd.read_excel(
        EXTERNAL / "fuel_poverty_lsoa/fuel-poverty-sub-regional-2026-2024-data-tables.xlsx",
        sheet_name="Table 4",
        header=2,
    )
    f = (
        f[f["LSOA Code"].astype(str).str.match(r"E01\d{6}$")]
        .set_index("LSOA Code")
        .reindex(d.index)
    )
    d["homes_fuel"] = pd.to_numeric(f["Number of households"], errors="coerce")
    d["fuelpoor"] = pd.to_numeric(f["Number of households in fuel poverty"], errors="coerce")
    p = (
        pd.read_csv(EXTERNAL / "ons/lsoa21_ew_population_weighted_centroids.csv")
        .set_index("lsoa_code")
        .reindex(d.index)
    )
    d[["x", "y"]] = metric(p.latitude, p.longitude)
    for k, (a_, b_) in SHARES.items():
        d[k] = 100 * d[a_] / d[b_]
    d.index.name = "lsoa"
    print(len(d), "LSOAs, missing values:", d.isna().sum()[lambda s: s > 0].to_dict())
    print(d[[*MEANS, *SHARES]].describe().T.round(2).to_string())
    AREAS.parent.mkdir(exist_ok=True)
    d.to_parquet(AREAS)
    (AREAS.parent / "README.md").write_text(
        "# LSOA 2021 table for England\nBuilt by code/scripts/hospital_places/neighbourhood.py from ../iod2025, ../census2021_lsoa, "
        "../fuel_poverty_lsoa and ../ons (see the README files there). No hospital data. Open Government Licence v3.0.\n"
    )


def everyone():
    """Sites of both years, one row per site code, and metered sites that are not in the return."""
    d = (
        pd.concat([sites(y) for y in YEARS[::-1]])
        .drop_duplicates("site_code")
        .reset_index(drop=True)
    )
    r = (
        pd.read_csv(HOME.parents[2] / "hospital_forecast_v2/roster.csv")
        .sort_values("j")
        .reset_index(drop=True)
    )
    from grid import load

    r[["latitude", "longitude"]] = load("main")["coords"][:77]
    r = r[~r.site.isin(d.site_code)]
    r[["x", "y"]] = metric(r.latitude, r.longitude)
    r = r.rename(columns={"site": "site_code", "trust": "trust_code"}).assign(type="metered only")
    print("metered sites without a row in the return:", len(r))
    return pd.concat([d, r])[
        ["site_code", "trust_code", "type", "nhs", "latitude", "longitude", "x", "y", "size"]
    ].reset_index(drop=True)


def polygons():
    import geopandas as gp

    g = gp.read_parquet(EXTERNAL / "ons/lsoa21_ruc21_bsc.parquet").to_crs(27700)
    return g[g.LSOA21CD.str.startswith("E")].reset_index(drop=True)


def average(a, near, w):
    """Weighted averages of the LSOAs in ``near`` with extra weights ``w``."""
    s = a.iloc[near]
    out = {k: np.average(s[k], weights=w * s.population) for k in MEANS}
    for k, (n, m) in SHARES.items():
        ok = s[n].notna().to_numpy()
        out[k] = 100 * (w * s[n])[ok].sum() / (w * s[m])[ok].sum()
    return out


def surroundings():
    import geopandas as gp

    a, d = pd.read_parquet(AREAS), everyone()
    g = polygons()
    p = gp.GeoDataFrame(
        d[["site_code"]], geometry=gp.points_from_xy(1000 * d.x, 1000 * d.y), crs=27700
    )
    hit = gp.sjoin_nearest(p, g[["LSOA21CD", "geometry"]], distance_col="metres")
    hit = hit[~hit.index.duplicated()].sort_index()
    d["lsoa"], d["lsoa_metres"] = hit.LSOA21CD.to_numpy(), hit.metres.to_numpy()
    tree, xy = cKDTree(a[["x", "y"]].to_numpy()), d[["x", "y"]].to_numpy()
    own = a.index.get_indexer(d.lsoa)
    assert (own >= 0).all()
    for k in (*MEANS, *SHARES):
        d[f"{k}_own"] = a[k].to_numpy()[own]
    for r in RADII:
        rows, n = [], []
        for i, near in enumerate(tree.query_ball_point(xy, r)):
            n.append(len(near))
            near = near or [tree.query(xy[i])[1]]
            rows.append(
                average(a, near, np.ones(len(near)))
                | dict(density=np.log(max(a.population.iloc[near].sum(), 1) / (np.pi * r**2)))
            )
        d = d.join(pd.DataFrame(rows).add_suffix(f"_{r}km"))
        d[f"areas_{r}km"] = n
    rows = []
    for i, near in enumerate(tree.query_ball_point(xy, 15)):
        near = np.array(near or [tree.query(xy[i])[1]])
        rows.append(
            average(a, near, np.exp(-np.hypot(*(a[["x", "y"]].to_numpy()[near] - xy[i]).T) / 3))
        )
    d = d.join(pd.DataFrame(rows).add_suffix("_kernel"))
    d.to_parquet(PRIVATE / "places_neighbourhood.parquet")
    print(
        len(d),
        "sites; LSOAs within",
        {r: d[f"areas_{r}km"].describe().round(0).to_dict() for r in RADII},
    )


# ---- area-to-point kriging -----------------------------------------------------------------------------------------
def points(g, a, m=12, seed=3):
    """m points inside each LSOA and their weights."""
    import shapely

    rng = np.random.default_rng(seed)
    P, W = np.empty((len(a), m, 2)), np.empty((len(a), m))
    shape = g.set_index("LSOA21CD").geometry
    xy = a[["x", "y"]].to_numpy()
    for i, code in enumerate(a.index):
        s = shape.get(code)
        x0, y0, x1, y1 = s.bounds
        got = np.empty((0, 2))
        while len(got) < m:
            q = rng.uniform((x0, y0), (x1, y1), (200, 2))
            got = np.r_[got, q[shapely.contains_xy(s, q[:, 0], q[:, 1])]]
        P[i] = got[:m] / 1000
        W[i] = np.exp(-np.hypot(*(P[i] - xy[i]).T) / (0.35 * np.sqrt(s.area / 1e6)))
    return P, W / W.sum(1, keepdims=True)


def block(P, W, Q, V, scale):
    """Average correlation between areas [n, m, 2] and areas [k, l, 2]."""
    h = np.sqrt(((P.reshape(-1, 1, 2) - Q.reshape(1, -1, 2)) ** 2).sum(-1))
    C = np.exp(-h / scale) * W.reshape(-1, 1) * V.reshape(1, -1)
    return C.reshape(len(P), P.shape[1], len(Q), Q.shape[1]).sum((1, 3))


def estimate(a, P, W, z, centres, n=80):
    P, W = P[:, :6], W[:, :6] / W[:, :6].sum(1, keepdims=True)  # half of the points are enough here
    tree = cKDTree(a[["x", "y"]].to_numpy())
    sets = [tree.query(c, n)[1] for c in centres]
    sets = [s[np.isfinite(z[s])] for s in sets]

    def nll(theta):
        scale, own = (
            np.exp(theta[0]),
            1 / (1 + np.exp(-theta[1])),
        )  # own: part that belongs to one LSOA alone
        total = 0
        for s in sets:
            K = (1 - own) * block(P[s], W[s], P[s], W[s], scale) + own * np.eye(len(s))
            L = np.linalg.cholesky(K + 1e-8 * np.eye(len(s)))
            u, v = np.linalg.solve(L, np.ones(len(s))), np.linalg.solve(L, z[s])
            r = v - u * (u @ v) / (u @ u)
            total += 0.5 * (
                (len(s) - 1) * np.log(r @ r) + 2 * np.log(np.diag(L)).sum() + np.log(u @ u)
            )
        return total

    best = minimize(
        nll,
        [np.log(2.0), -0.5],
        method="Nelder-Mead",
        options=dict(xatol=0.03, fatol=0.05, maxiter=60),
    )
    return float(np.exp(best.x[0])), float(1 / (1 + np.exp(-best.x[1])))


def predict_area(s, P, W, z, scale, own, targets):
    """Prediction (mean, s.d.) of the smooth surface over each target (points, weights) from the areas s."""
    n = len(s)
    K = (1 - own) * block(P[s], W[s], P[s], W[s], scale) + own * np.eye(n) + 1e-8 * np.eye(n)
    Ki = np.linalg.inv(K)
    one = Ki.sum(1)
    mean = one @ z[s] / one.sum()
    r = z[s] - mean
    sill = r @ Ki @ r / (n - 1)
    out = []
    for Q, V in targets:
        k = (1 - own) * block(P[s], W[s], Q[None], V[None], scale)[:, 0]
        c0 = (1 - own) * block(Q[None], V[None], Q[None], V[None], scale)[0, 0]
        out += [
            mean + k @ Ki @ r,
            np.sqrt(max(sill * (c0 - k @ Ki @ k + (1 - one @ k) ** 2 / one.sum()), 0)),
        ]
    return out, sill


def kriging():
    a, d, g = (
        pd.read_parquet(AREAS),
        pd.read_parquet(PRIVATE / "places_neighbourhood.parquet"),
        polygons(),
    )
    P, W = points(g, a)
    name = next(c for c in g if c.upper() in {"RUC21NM", "RUC21_NAME"})
    rural = (
        g.set_index("LSOA21CD")[name].str.contains("rural", case=False).reindex(a.index).to_numpy()
    )
    xy = a[["x", "y"]].to_numpy()
    tree, own = cKDTree(xy), a.index.get_indexer(d.lsoa)
    rng, rows, check = np.random.default_rng(20261227), [], []
    ring = np.linspace(0, 2 * np.pi, 9)[:-1]
    disc = {
        r: np.concatenate(
            [
                [[0, 0]],
                *[q * r * np.c_[np.cos(ring + q), np.sin(ring + q)] for q in (0.35, 0.65, 0.92)],
            ]
        )
        for r in (2, 5)
    }
    for k in KRIGED:
        z, fitted = a[k].to_numpy(float), {}
        for place in (False, True):
            centres = xy[rng.choice(np.flatnonzero(rural == place), 50, replace=False)]
            fitted[place] = estimate(a, P, W, z, centres)
            print(k, place, fitted[place], flush=True)
        res = []
        for i, c in enumerate(d[["x", "y"]].to_numpy()):
            s = tree.query(c, 60)[1]
            s = s[np.isfinite(z[s])]
            scale, alone = fitted[bool(rural[own[i]])]
            targets = [(c[None], np.ones(1))] + [
                (c + disc[r], np.full(len(disc[r]), 1 / len(disc[r]))) for r in (2, 5)
            ]
            res.append(predict_area(s, P, W, z, scale, alone, targets)[0])
        d[
            [
                f"{k}_{v}"
                for v in ("krig", "krig_sd", "krig2km", "krig2km_sd", "krig5km", "krig5km_sd")
            ]
        ] = np.array(res)
        # check: 3,000 random LSOAs are predicted from their neighbours alone
        for j in rng.choice(np.flatnonzero(np.isfinite(z)), 3000, replace=False):
            s = tree.query(xy[j], 61)[1]
            s = s[(s != j) & np.isfinite(z[s])]
            scale, alone = fitted[bool(rural[j])]
            (m, sd), sill = predict_area(s, P, W, z, scale, alone, [(P[j], W[j])])
            check.append(
                (
                    k,
                    rural[j],
                    z[j],
                    m,
                    np.sqrt(sd**2 + alone * sill),
                    z[s].mean(),
                    z[s[0]],
                    z[s].std(),
                )
            )
        for place, (scale, alone) in fitted.items():
            rows.append(
                dict(
                    indicator=k,
                    place="rural" if place else "urban",
                    practical_range_km=3 * scale,
                    own_part_pct=100 * alone,
                )
            )
        print(rows[-2:], flush=True)
    c = pd.DataFrame(
        check, columns=["indicator", "rural", "z", "mean", "sd", "local", "nearest", "local_sd"]
    )
    r = pd.DataFrame(rows).set_index(["indicator", "place"])
    for (k, place), v in c.groupby(["indicator", c.rural.map({True: "rural", False: "urban"})]):
        e = lambda m: ((v.z - m) ** 2).mean()  # noqa: E731, B023
        r.loc[
            (k, place),
            ["checked", "skill_against_local_mean_pct", "skill_against_nearest_pct", "cover90_pct"],
        ] = (
            len(v),
            100 * (1 - e(v["mean"]) / e(v.local)),
            100 * (1 - e(v["mean"]) / e(v.nearest)),
            100 * ((v.z - v["mean"]).abs() < 1.6449 * v.sd).mean(),
        )
    r.reset_index().to_csv(OUT / "area_to_point_check.csv", index=False, float_format="%.4g")
    print(r.round(1).to_string())
    d.to_parquet(PRIVATE / "places_neighbourhood.parquet")


def compare():
    a, d = pd.read_parquet(AREAS), pd.read_parquet(PRIVATE / "places_neighbourhood.parquet")
    d = d[d.type.ne("metered only")].reset_index(drop=True)
    kind = d.type.map(
        {
            "acute": "acute",
            "community": "other inpatient",
            "mental health": "other inpatient",
            "non-inpatient": "other clinical",
        }
    )
    rows = []
    for group in ("all", "acute", "other inpatient", "other clinical"):
        s = d if group == "all" else d[kind.eq(group)]
        for k in (
            "imd",
            "fuel_poverty",
            "age75",
            "bad_health",
            "overcrowded",
            "no_central_heating",
        ):
            w = a.population.to_numpy()
            r = dict(
                group=group,
                indicator=k,
                sites=len(s),
                trusts=s.trust_code.nunique(),
                england=np.average(a[k].fillna(a[k].mean()), weights=w),
            )
            gap = s[f"{k}_own"] - s[f"{k}_5km"]
            r |= dict(
                own=s[f"{k}_own"].mean(),
                km2=s[f"{k}_2km"].mean(),
                km5=s[f"{k}_5km"].mean(),
                km10=s[f"{k}_10km"].mean(),
                gap_mean=gap.mean(),
                gap_sd=gap.std(),
                sd_5km=s[f"{k}_5km"].std(),
                rank_own_5km=s[f"{k}_own"].corr(s[f"{k}_5km"], method="spearman"),
                rank_2km_10km=s[f"{k}_2km"].corr(s[f"{k}_10km"], method="spearman"),
            )
            q = pd.qcut(a[k], 5, labels=False, retbins=True)[1][1:-1]
            r["same_fifth_pct"] = (
                100 * (np.digitize(s[f"{k}_own"], q) == np.digitize(s[f"{k}_5km"], q)).mean()
            )
            r["own_most_deprived_fifth_pct"] = 100 * (s[f"{k}_own"] > q[-1]).mean()
            if k in KRIGED and f"{k}_krig" in s:
                r |= dict(
                    kriged_at_site=s[f"{k}_krig"].mean(),
                    kriged_sd_median=s[f"{k}_krig_sd"].median(),
                    kriged5_sd_median=s[f"{k}_krig5km_sd"].median(),
                    own_outside_90_pct=100
                    * (
                        (s[f"{k}_own"] - s[f"{k}_krig5km"]).abs() > 1.6449 * s[f"{k}_krig5km_sd"]
                    ).mean(),
                )
            W = np.r_[
                [np.ones(len(s))],
                np.random.default_rng(1).exponential(size=(1999, s.trust_code.nunique()))[
                    :, pd.factorize(s.trust_code)[0]
                ],
            ]
            v = (W @ gap.to_numpy()) / W.sum(1)
            r |= dict(gap_lo95=np.percentile(v[1:], 2.5), gap_hi95=np.percentile(v[1:], 97.5))
            rows.append(r)
    o = pd.DataFrame(rows)
    o.to_csv(OUT / "own_area_and_surroundings.csv", index=False, float_format="%.4g")
    print(o.round(2).to_string())


if __name__ == "__main__":
    {"areas": areas, "sites": surroundings, "kriging": kriging, "compare": compare}[sys.argv[1]]()

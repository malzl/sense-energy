"""Energy efficiency of the NHS estate across England and over time, and what it means for demand in heat and cold.

ERIC returns 2022/23 to 2025/26, clinical sites. Efficiency here is energy used per floor area relative to
sites of the same type and size: electricity (use, not only grid supply) and heat (gas, oil, steam, hot water and
other heating fuel; fuel for CHP is excluded where it is reported). ERIC has no energy rating. Official Display
Energy Certificate ratings exist for about 50 of the 77 metered sites.

    python estate_efficiency.py places | time | ratings
"""

import sys

import numpy as np
import pandas as pd
from national import TYPES
from rural_urban import classify
from visit_areas import INTERIM, ROOT

EXPLORE = ROOT / "results/experiments/clinical_review/profiles/figure_agent/current/explore"
YEARS = ("2022_23", "2023_24", "2024_25", "2025_26")
DRAWS = 1999


def older():
    """2022/23 from the raw return, with the column names of the later years."""
    d = pd.read_csv(
        ROOT / "code/data/external/eric_2022_23/site.csv", encoding="latin-1", low_memory=False
    )
    c = {x.split(" (")[0].strip(): x for x in d.columns}
    num = lambda k: pd.to_numeric(d[c[k]].astype(str).str.replace(",", ""), errors="coerce")  # noqa: E731
    out = pd.DataFrame(
        {
            "site_code": d["Site Code"],
            "trust_code": d["Trust Code"],
            "site_type": d["Site Type"],
            "commissioning_region": d["Commissioning Region"],
        }
    )
    out["gia_m2"] = num("Gross internal floor area")
    out["elec_kwh"] = sum(
        num(k).fillna(0) for k in c if k.startswith("Electricity - ") and k.endswith("consumed")
    )
    for a, b in (
        ("gas_kwh", "Gas consumed"),
        ("oil_kwh", "Oil consumed"),
        ("steam_kwh", "Steam consumed"),
        ("hot_water_kwh", "Hot water consumed"),
        ("led_pct", "LED lighting coverage"),
        ("heat_pumps", "Heat pumps installed on site"),
        ("overheating_occurrences", "Overheating occurrences triggering a risk assessment"),
        ("max_demand_kw", "Maximum electrical demand"),
        ("capacity_kva", "Available electrical capacity"),
    ):
        out[a] = num(b)
    return out


def year(y):
    d = older() if y == "2022_23" else pd.read_parquet(INTERIM / f"eric_{y}_site.parquet")
    d = d[d.site_type.isin(TYPES) & (d.gia_m2 > 0) & (d.elec_kwh > 0)].copy()
    zero = pd.Series(0.0, d.index)
    get = lambda k: d[k].fillna(0) if k in d else zero  # noqa: E731
    d["elec"] = (d.elec_kwh + get("chp_elec_output_kwh") - get("exported_elec_kwh")) / d.gia_m2
    d["heat"] = (
        get("gas_kwh")
        + get("oil_kwh")
        + get("steam_kwh")
        + get("hot_water_kwh")
        + get("renewable_heat_kwh")
        - get("chp_gas_input_kwh")
    ) / d.gia_m2
    d["kind"] = d.site_type.map(TYPES)
    d["london"] = d.commissioning_region.str.upper().str.startswith("LONDON")
    d["region"] = (
        d.commissioning_region.str.upper().str.replace(" COMMISSIONING REGION", "").str.title()
    )
    d["year"] = y
    return d[d.elec.between(10, 500)]


def weights(trust, seed=20261222):
    code, u = pd.factorize(trust)
    return np.r_[
        [np.ones(len(trust))],
        np.random.default_rng(seed).exponential(size=(DRAWS, len(u)))[:, code],
    ]


def wls(X, y, W):
    A = np.einsum("bi,ij,ik->bjk", W, X, X, optimize=True) + 1e-8 * np.eye(X.shape[1])
    return np.linalg.solve(A, (W @ (X * y[:, None]))[..., None])[:, 0, 0]


def ci(b):
    return dict(estimate=b[0], lo95=np.percentile(b[1:], 2.5), hi95=np.percentile(b[1:], 97.5))


def controls(d):
    lg = np.log(d.gia_m2.to_numpy())
    lg = lg - lg.mean()
    k = pd.get_dummies(d.kind).to_numpy(float)
    return np.c_[k, lg, lg**2, lg * d.kind.eq("acute").to_numpy()]


METRICS = {  # name: (column or function, log scale)
    "electricity per m2 (%)": ("elec", True),
    "heat per m2 (%)": ("heat", True),
    "LED lighting (points)": ("led_pct", False),
    "built since 1995 (points)": ("new", False),
    "sites with a heat pump (points)": ("hp", False),
    "sites reporting overheating (points)": ("over", False),
    "peak as share of capacity (points)": ("load", False),
}


def flags(d):
    d = d.copy()
    d["hp"] = 100.0 * (d.heat_pumps.fillna(0) > 0)
    d["over"] = np.where(
        d.overheating_occurrences.notna(), 100.0 * (d.overheating_occurrences > 0), np.nan
    )
    share = 100 * d.max_demand_kw / (0.95 * d.capacity_kva)
    d["load"] = share.where((d.capacity_kva > 0) & (d.max_demand_kw > 0) & share.between(1, 120))
    if "mean_build_year" in d:
        d["new"] = 100.0 * (d.mean_build_year >= 1995)
    return d


def places():
    rows = []
    for y in ("2024_25", "2025_26"):
        d = flags(year(y))
        d = d[d.latitude.notna()].reset_index(drop=True)
        d["kind_place"] = classify(d.latitude, d.longitude).kind.to_numpy()
        north = d.region.isin(["North East And Yorkshire", "North West"])
        south = d.region.isin(["East Of England", "South East", "South West"])
        for name, one, use in (
            ("London", d.london, d.london | True),
            ("North", north, north | south),
            ("Rural", d.kind_place.eq("rural"), ~d.london),
        ):
            for metric, (col, log) in METRICS.items():
                v = d[col].astype(float)
                ok = (use & v.notna() & (v.gt(5) if log else True)).to_numpy()
                s = d[ok]
                yv = np.log(v[ok]).to_numpy() if log else v[ok].to_numpy()
                W = weights(s.trust_code)
                for label, X in (
                    ("as reported", np.ones((ok.sum(), 1))),
                    ("same type and size", controls(s)),
                ):
                    b = wls(np.c_[one[ok].to_numpy(float), X], yv, W)
                    rows.append(
                        dict(
                            year=y,
                            comparison=name,
                            metric=metric,
                            controls=label,
                            sites=int(one[ok].sum()),
                            others=int((~one[ok]).sum()),
                            **ci(100 * np.expm1(b) if log else b),
                        )
                    )
    save(rows, "efficiency_places")
    d = flags(year("2024_25"))
    g = d.groupby("region").agg(
        sites=("elec", "size"),
        elec=("elec", "median"),
        heat=("heat", "median"),
        led=("led_pct", "mean"),
        heat_pump=("hp", "mean"),
        overheating=("over", "mean"),
        load=("load", "median"),
    )
    g.to_csv(EXPLORE / "data/efficiency_regions.csv", float_format="%.4g")
    print(g.round(1).to_string())


def time():
    d = pd.concat([flags(year(y)) for y in YEARS])
    counts = d.groupby("site_code").year.nunique()
    d = d[d.site_code.isin(counts[counts == len(YEARS)].index)]
    size = d.groupby("site_code").gia_m2.agg(["min", "max"])
    d = d[
        d.site_code.isin(size.index[size["max"] < 1.25 * size["min"]])
    ]  # same buildings throughout
    print(
        "sites in all four years with stable floor area",
        d.site_code.nunique(),
        "trusts",
        d.trust_code.nunique(),
    )
    chp = pd.concat(
        [
            pd.read_parquet(INTERIM / f"eric_{y}_site.parquet")[["site_code", "chp_units"]]
            for y in YEARS[1:]
        ]
    )
    late = pd.concat(
        [
            pd.read_parquet(INTERIM / f"eric_{y}_site.parquet")[
                ["site_code", "chp_elec_output_kwh"]
            ]
            for y in YEARS[2:]
        ]
    )
    with_chp = set(chp.site_code[chp.chp_units.fillna(0) > 0]) | set(
        late.site_code[late.chp_elec_output_kwh.fillna(0) > 0]
    )
    d = d[~d.site_code.isin(with_chp)]  # returns before 2024/25 do not give CHP output or fuel
    print("without CHP in any year", d.site_code.nunique(), "trusts", d.trust_code.nunique())
    d["place"] = np.where(
        d.london,
        "London",
        np.where(
            d.region.isin(["North East And Yorkshire", "North West"]),
            "North",
            np.where(d.region.eq("Midlands"), "Midlands", "South"),
        ),
    )
    rows = []
    for place in ("England", "London", "North", "Midlands", "South"):
        s = d if place == "England" else d[d.place.eq(place)]
        for metric in (
            "electricity per m2 (%)",
            "heat per m2 (%)",
            "LED lighting (points)",
            "sites with a heat pump (points)",
            "sites reporting overheating (points)",
        ):
            col, log = METRICS[metric]
            p = s.pivot(index="site_code", columns="year", values=col).astype(float)
            p = np.log(p.where(p > 5)) if log else p
            p = p.dropna()
            if log:  # a site whose return changes by more than a factor of three between two years is a reporting error
                p = p[(p.max(axis=1) - p.min(axis=1)) < np.log(3)]
            W = weights(
                s.drop_duplicates("site_code").set_index("site_code").trust_code.reindex(p.index)
            )
            for y in YEARS:
                m = (W @ p[y].to_numpy()) / W.sum(1)
                c = (W @ (p[y] - p[YEARS[0]]).to_numpy()) / W.sum(1)
                rows.append(
                    dict(
                        place=place,
                        metric=metric,
                        year=y,
                        sites=len(p),
                        level=np.exp(m[0]) if log else m[0],
                        **ci(100 * np.expm1(c) if log else c),
                    )
                )
    save(rows, "efficiency_time")


def ratings():
    """The 77 metered sites: by peers' efficiency (ERIC) and official rating (DEC)."""
    e = year("2024_25").reset_index(drop=True)
    for k in ("elec", "heat"):
        ok = e[k] > 5
        X = controls(e[ok])
        z = np.log(e.loc[ok, k])
        e.loc[ok, k + "_peer"] = 100 * np.expm1(z - X @ np.linalg.lstsq(X, z, rcond=None)[0])
    e = e.set_index("site_code")
    r = (
        pd.read_csv(ROOT / "results/experiments/hospital_forecast_v2/roster.csv")
        .sort_values("j")
        .reset_index(drop=True)
    )
    r = r.join(e[["elec_peer", "heat_peer", "gia_m2"]], on="site")
    dec = pd.read_parquet(INTERIM / "dec_sites.parquet").set_index("site_code")
    r["rating"] = r.site.map(dec.dec_operational_rating)
    r["cooled"] = r.site.map(dec.dec_cooled_share)
    with np.load(ROOT / "results/experiments/hospital_forecast_v2/panel.npz") as f:
        day = pd.DatetimeIndex(f["day"][::48])
        q = f["y"].reshape(-1, 48, 77).astype(float).sum(1)
        q[f["clock_change"][::48].astype(bool)] = np.nan
        hol = f["holiday"][::48].astype(bool)
    from grid import load
    from visits_national import local_weather

    xy = np.asarray(load("main")["coords"])[:77]
    use = (
        (day >= "2023-06-01") & (day.dayofweek < 5) & ~hol & ~((day.month == 12) & (day.day >= 24))
    )
    day, q = day[use], q[use]
    w, _ = local_weather(day, xy[:, 0], xy[:, 1])
    out = []
    for j in range(
        77
    ):  # % of weekday mean per degree below 12 and above 18, same month of the year removed only for level by year
        ok = np.isfinite(q[:, j])
        t = w["t_mean"][ok, j]
        yr = pd.get_dummies(day[ok].year).to_numpy(float)
        wd = pd.get_dummies(day[ok].dayofweek).to_numpy(float)[:, 1:]
        X = np.c_[np.maximum(12 - t, 0), np.maximum(t - 18, 0), yr, wd]
        v = 100 * q[ok, j] / q[ok, j].mean()
        b = np.linalg.lstsq(X, v, rcond=None)[0]
        out.append(dict(cold=b[0], hot=b[1], level=q[ok, j].mean() / 24))
    r = pd.concat([r, pd.DataFrame(out)], axis=1)
    with np.load(EXPLORE.parent / "fig4_peaks/private/large.npz") as f:
        t = f["total"].sum(0).sum(1)
    r["crps"] = (100 * t[..., 1] / t[..., 0]).ravel()
    r["service"] = np.select(
        [r.acute.astype(bool), r.inpatient.astype(bool)],
        ["acute", "other inpatient"],
        "other clinical",
    )
    rows = []
    for by, col in (
        ("official rating (DEC)", "rating"),
        ("electricity against peers (ERIC)", "elec_peer"),
        ("heat against peers (ERIC)", "heat_peer"),
    ):
        s = r[r[col].notna()].copy()
        if col == "rating":
            s["group"] = np.where(
                s.rating <= 75, "A to C", np.where(s.rating <= 100, "D", "E to G")
            )
            order = ["A to C", "D", "E to G"]
        else:
            s["group"] = pd.qcut(s[col], 3, labels=["low use", "middle", "high use"]).astype(str)
            order = ["low use", "middle", "high use"]
        W = weights(s.trust.str.strip())
        kinds = pd.get_dummies(s.service).to_numpy(float)
        for metric, unit in (
            ("cold", "% per °C below 12 °C"),
            ("hot", "% per °C above 18 °C"),
            ("crps", "CRPS (% of mean)"),
        ):
            v = s[metric].to_numpy()
            for g in order:
                m = s.group.eq(g).to_numpy()
                rows.append(
                    dict(
                        by=by,
                        outcome=metric,
                        unit=unit,
                        group=g,
                        sites=int(m.sum()),
                        trusts=s.trust[m].str.strip().nunique(),
                        **ci((W[:, m] @ v[m]) / W[:, m].sum(1)),
                    )
                )
            keep = s.group.isin([order[0], order[2]]).to_numpy()
            X = np.c_[s.group.eq(order[2]).to_numpy(float), kinds][keep]
            rows.append(
                dict(
                    by=by,
                    outcome=metric,
                    unit=unit,
                    group=f"{order[2]} minus {order[0]}, same services",
                    sites=int(keep.sum()),
                    trusts=s.trust[keep].str.strip().nunique(),
                    **ci(wls(X, v[keep], W[:, keep])),
                )
            )
    save(rows, "efficiency_groups")
    # stress test of the rating result: composition, single trusts and sites, medians
    s = r[r.rating.notna() & (r.rating.le(75) | r.rating.gt(100))].reset_index(drop=True)
    poor = s.rating.gt(100).to_numpy()
    print(pd.crosstab(s.service, np.where(poor, "E to G", "A to C")).to_string())
    X = np.c_[poor.astype(float), pd.get_dummies(s.service).to_numpy(float)]
    one = lambda m: np.linalg.lstsq(X[m], s.hot.to_numpy()[m], rcond=None)[0][0]  # noqa: E731
    full = np.ones(len(s), bool)
    t = s.trust.str.strip()
    print("hot slope, E-G minus A-C, same services", round(one(full), 2))
    print(
        "  leaving one trust out", np.round(sorted(one((t != k).to_numpy()) for k in t.unique()), 2)
    )
    print(
        "  leaving one site out",
        np.round(
            [
                min(one(np.arange(len(s)) != k) for k in range(len(s))),
                max(one(np.arange(len(s)) != k) for k in range(len(s))),
            ],
            2,
        ),
    )
    print(
        "  by service",
        {
            k: (
                round(s.hot[poor & s.service.eq(k)].median(), 2),
                round(s.hot[~poor & s.service.eq(k)].median(), 2),
            )
            for k in s.service.unique()
        },
        "medians (poor, good)",
    )
    print(
        "services",
        r.groupby("service")[["cold", "hot", "crps"]].mean().round(2).to_string(),
        r[["rating", "elec_peer", "heat_peer", "cold", "hot", "crps"]]
        .corr("spearman")
        .round(2)
        .to_string(),
        sep="\n",
    )


def save(rows, name):
    out = pd.DataFrame(rows)
    out.to_csv(EXPLORE / f"data/{name}.csv", index=False, float_format="%.5g")
    print(name, out.round(2).to_string(), sep="\n")


if __name__ == "__main__":
    globals()[sys.argv[1]]()

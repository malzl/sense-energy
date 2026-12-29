"""What did real changes of equipment do, and is energy use linked to overheating and to free grid capacity? ERIC 2022/23 to 2025/26, England.

Protocol: results/experiments/clinical_review/profiles/scenarios/INTERVENTIONS.md, parts B, D and E. ERIC is reported by the trusts.

    python intervention_effects.py effects      change of energy use after a change of equipment   -> interventions/equipment.csv
    python intervention_effects.py overheating  who reports overheating                             -> interventions/overheating.csv
    python intervention_effects.py capacity     free capacity of the grid connection                -> interventions/capacity.csv
"""

import sys

import numpy as np
import pandas as pd
from eric_money import ROOT, SITE, number, read, site

HOME = ROOT / "results/experiments/clinical_review/profiles/scenarios"
OUT, PRIV = HOME / "interventions", HOME / "private"
YEARS = list(SITE)
DRAWS = 1000
MORE = {
    "water": "water volume", "overheating": "overheating occurrences triggering a risk assessment", "max_kw": "maximum electrical demand",
    "kva": "available electrical capacity", "heat_pumps": "heat pumps installed on site", "oil": "oil consumed", "steam": "steam consumed",
    "hot_water": "hot water consumed", "chp_out": "electrical energy output of chp system/s", "flood": "flood occurrences triggering a risk assessment",
    "incidents": "clinical service incidents caused by estates and infrastructure failure related to critical infrastructure risk",
    "equipment": "electro bio medical equipment maintenance", "volume": "site heated volume", "solar": "electricity - trust owned solar consumed",
}  # fmt: skip
AGES = {
    "pre 1948": 1930,
    "1948 to 1954": 1951,
    "1955 to 1964": 1960,
    "1965 to 1974": 1970,
    "1975 to 1984": 1980,
    "1985 to 1994": 1990,
    "1995 to 2004": 2000,
    "2005 to 2014": 2010,
    "2015 to 2024": 2020,
    "2025 to 2034": 2025,
}


def year(y):
    d, raw = site(y), read(*SITE[y])
    for k, name in MORE.items():
        c = name if name in raw else next((c for c in raw if c.startswith(name)), None)
        d[k] = number(raw, c) if c else np.nan
    age = {
        m: number(raw, f"age profile - {k}").fillna(0)
        for k, m in AGES.items()
        if f"age profile - {k}" in raw
    }
    total = sum(age.values())
    d["built"] = (sum(m * v for m, v in age.items()) / total).where(total.between(95, 105))
    d["region"] = raw["commissioning region"].astype(str).str.upper().str.split(" COMM").str[0]
    d["heat_kwh"] = d.gas_kwh + d[["oil", "steam", "hot_water"]].fillna(0).sum(axis=1)
    d["year"] = y
    d["site_code"] = d.site_code.str.strip()
    return d[d.kind.notna() & (d.area > 0)].drop_duplicates("site_code")


def table():
    f = PRIV / "interventions_eric.parquet"
    if f.exists():
        return pd.read_parquet(f)
    d = pd.concat([year(y) for y in YEARS], ignore_index=True)
    c = pd.read_parquet(PRIV / "city_heat_sites.parquet").drop_duplicates("site_code")
    d = d.merge(
        c[
            [
                "site_code",
                "hot_city",
                "night_city",
                "imd_5km",
                "age75_5km",
                "bad_health_5km",
                "building",
                "people",
                "density_5km",
            ]
        ],
        on="site_code",
        how="left",
    )
    size = d.groupby(["year", "kind"]).area.transform(lambda v: pd.qcut(v, 3, labels=False))
    d["stratum"] = d.kind.astype(str) + size.astype(int).astype(str)
    d.to_parquet(f)
    return d


def demean(v, code, u):
    n = np.bincount(code, u)
    return v - (np.bincount(code, u * v) / np.maximum(n, 1e-12))[code]


def fit(d, y, xs, cell, draws=DRAWS, seed=7):
    """Slopes with one fixed effect; intervals from exponential weights on trusts."""
    k = np.isfinite(d[[y, *xs]].astype(float)).all(axis=1)
    d = d[k]
    code = pd.factorize(cell[k])[0]
    trust, names = pd.factorize(d.trust_code)
    w = np.random.default_rng(seed).exponential(size=(draws + 1, len(names)))
    w[0] = 1
    Y, X = d[y].to_numpy(float), d[xs].to_numpy(float)
    b = np.empty((draws + 1, len(xs)))
    for i in range(draws + 1):
        u = w[i, trust]
        Xd = np.stack([demean(X[:, j], code, u) for j in range(len(xs))], 1)
        yd = demean(Y, code, u)
        b[i] = np.linalg.lstsq((Xd * u[:, None]).T @ Xd, (Xd * u[:, None]).T @ yd, rcond=None)[0]
    return b, len(d), len(names)


def pairs(d, step=1):
    out = []
    for i in range(len(YEARS) - step):
        a, b = (d[d.year.eq(YEARS[j])].set_index("site_code") for j in (i, i + step))
        s = a.index.intersection(b.index)
        a, b = a.loc[s], b.loc[s]
        p = pd.DataFrame(
            {
                "trust_code": b.trust_code,
                "stratum": a.stratum,
                "pair": i,
                "region": b.region,
                "kind": a.kind,
            }
        )
        p["fine"] = ~(a.chp | b.chp) & ((b.area / a.area - 1).abs() < 0.05)
        for k, lo, hi in (("elec_kwh", 10, 500), ("heat_kwh", 10, 800), ("water", 0.05, 10)):
            ua, ub = a[k] / a.area, b[k] / b.area
            p["d_" + k] = 100 * np.log(ub / ua).where(ua.between(lo, hi) & ub.between(lo, hi))
        p["led"] = ((b.led - a.led) / 10).where(a.led.between(0, 100) & b.led.between(0, 100))
        p["led_start"] = a.led / 10
        p["pump_new"] = ((a.heat_pumps.fillna(0) == 0) & (b.heat_pumps > 0)).astype(float)
        p["spend"] = (b.backlog_spend / b.area / 10).clip(upper=20)
        p["area_change"] = 100 * np.log(b.area / a.area)
        out.append(p.reset_index())
    return pd.concat(out, ignore_index=True)


NAMES = {
    "d_elec_kwh": "electricity",
    "d_heat_kwh": "heating fuel",
    "d_water": "water (negative control)",
}


def effects():
    d = table()
    rows = []

    def add(label, p, ys, xs, cell):
        for y in ys:
            v = p[p.fine].copy()
            lim = v[y].quantile([0.01, 0.99])
            v[y] = v[y].clip(*lim)
            b, n, t = fit(v, y, xs, cell[p.fine])
            for j, x in enumerate(xs):
                rows.append(
                    (
                        label,
                        NAMES.get(y, y),
                        x,
                        b[0, j],
                        *np.percentile(b[1:, j], [2.5, 97.5]),
                        n,
                        t,
                        int((v[x].abs() > 0).sum()),
                    )
                )

    xs, ys = ["led", "pump_new", "spend"], list(NAMES)
    p = pairs(d)
    base = p.stratum + "|" + p.pair.astype(str)
    add("one year", p, ys, xs, base)
    add(
        "one year, region and year fixed",
        p,
        ys,
        xs,
        p.kind.astype(str) + p.region + p.pair.astype(str),
    )
    add("one year, within trusts", p, ys, xs, p.trust_code + p.pair.astype(str))
    q = pairs(d, 2)
    add("two years", q, ys, xs, q.stratum + "|" + q.pair.astype(str))
    q = pairs(d, 3)
    add("three years", q, ys, xs, q.stratum)
    # Placebo: the change of equipment in the following year cannot act on the change of energy use now.
    nxt = p.assign(pair=p.pair - 1)[["site_code", "pair", *xs, "fine"]].rename(
        columns={"fine": "fine2"}
    )
    e = p.drop(columns=xs).merge(nxt, on=["site_code", "pair"])
    e["fine"] &= e.fine2
    add("before the change (placebo)", e, ys, xs, e.stratum + "|" + e.pair.astype(str))
    lag = p.assign(pair=p.pair + 1)[["site_code", "pair", *xs, "fine"]].rename(
        columns={"fine": "fine2"}
    )
    e = p.drop(columns=xs).merge(lag, on=["site_code", "pair"])
    e["fine"] &= e.fine2
    add("the year after the change", e, ys, xs, e.stratum + "|" + e.pair.astype(str))
    t = pd.DataFrame(
        rows,
        columns=["design", "outcome", "cause", "effect", "lo", "hi", "pairs", "trusts", "changed"],
    )
    t.to_csv(OUT / "equipment.csv", index=False)
    print(t.round(2).to_string())


def overheating():
    d = table()
    d = d[d.overheating.notna()].copy()
    d["report"] = 100.0 * (d.overheating > 0)
    ok = (d.elec_kwh / d.area).between(10, 500)
    d["elec"] = np.log2(((d.elec_kwh + d.chp_out.fillna(0)) / d.area).where(ok))
    d["heat"] = np.log2(
        (d.heat_kwh / d.area).where((d.heat_kwh / d.area).between(10, 800) & ~d.chp)
    )
    d["old"] = -(d.built - 1980) / 10
    d["hot"] = d.hot_city / 5
    d["night"] = d.night_city / 10
    print(
        "sites with a report by year and kind\n",
        d.pivot_table(index="kind", columns="year", values="report", aggfunc=["mean", "size"])
        .round(1)
        .to_string(),
    )
    rows = []

    def add(label, v, xs, cell):
        b, n, t = fit(v, "report", xs, cell)
        base = v.report[np.isfinite(v[xs].astype(float)).all(axis=1)].mean()
        for j, x in enumerate(xs):
            rows.append((label, x, b[0, j], *np.percentile(b[1:, j], [2.5, 97.5]), base, n, t))

    st = d.stratum + d.year
    for x in ("elec", "heat", "old", "hot", "night", "building", "people"):
        v = d.copy()
        if x in ("building", "people"):
            v[x] = v[x] / 10
        add("alone", v, [x], st)
    add("together", d, ["elec", "old", "hot"], st)
    add("within trusts", d, ["elec", "old", "hot"], d.trust_code + d.year + d.kind)
    add(
        "elec, heat, old, within trusts", d, ["elec", "heat", "old"], d.trust_code + d.year + d.kind
    )
    for y in YEARS:
        v = d[d.year.eq(y)]
        add("within trusts " + y, v, ["elec", "old"], v.trust_code + v.kind)
        add("alone " + y, v, ["elec"], v.stratum)
    for k in ("acute", "community", "mental health"):
        v = d[d.kind.eq(k)]
        add("within trusts, " + k, v, ["elec", "old"], v.trust_code + v.year)
        add("alone, " + k, v, ["elec"], v.stratum + v.year)
    t = pd.DataFrame(
        rows,
        columns=["design", "trait", "points", "lo", "hi", "mean_share", "site_years", "trusts"],
    )
    t.to_csv(OUT / "overheating.csv", index=False)
    print(t.round(2).to_string())


def capacity():
    d = table()
    mean = d.elec_kwh / 8760
    d["used"] = 100 * d.max_kw / (0.95 * d.kva)
    ok = (d.max_kw / mean).between(1, 8) & d.used.between(2, 150) & (d.kva > 20)
    print(
        "sites with a plausible capacity by year",
        ok.groupby(d.year).sum().to_dict(),
        "of",
        (d.kva > 0).groupby(d.year).sum().to_dict(),
    )
    d = d[ok].copy()
    d["old"], d["hot"], d["night"] = -(d.built - 1980) / 10, d.hot_city / 5, d.night_city / 10
    d["elec"] = np.log2((d.elec_kwh / d.area).where((d.elec_kwh / d.area).between(10, 500)))
    d["building"], d["people"] = d.building / 10, d.people / 10
    d["imd"] = d.groupby("year").imd_5km.rank(pct=True) * 10
    d["over_report"] = (d.overheating > 0).astype(float).where(d.overheating.notna())
    d["led10"] = d.led / 10
    q = d.groupby(["kind"]).used.describe(percentiles=[0.1, 0.5, 0.9]).round(1)
    print(q.to_string())
    print(
        "above 80% / 90% / 100%:", {t: round(100 * (d.used > t).mean(), 1) for t in (80, 90, 100)}
    )
    s = d.pivot_table(index="site_code", columns="year", values="used")
    print("rank correlation between years\n", s.corr("spearman").round(2).to_string())
    rows = []
    for label, cell in (
        ("stratum and year", d.stratum + d.year),
        ("within trusts", d.trust_code + d.kind + d.year),
    ):
        for x in (
            "elec",
            "old",
            "hot",
            "night",
            "building",
            "people",
            "imd",
            "over_report",
            "led10",
        ):
            b, n, t = fit(d, "used", [x], cell)
            rows.append((label, x, b[0, 0], *np.percentile(b[1:, 0], [2.5, 97.5]), n, t))
    t = pd.DataFrame(
        rows, columns=["design", "trait", "points", "lo", "hi", "site_years", "trusts"]
    )
    t.to_csv(OUT / "capacity.csv", index=False)
    print(t.round(2).to_string())


if __name__ == "__main__":
    {"effects": effects, "overheating": overheating, "capacity": capacity}[sys.argv[1]]()

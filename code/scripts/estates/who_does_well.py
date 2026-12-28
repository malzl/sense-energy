"""Which kinds of NHS sites do well and which are neglected? ERIC 2024/25 and 2025/26, clinical sites in England.

Measures: energy use per floor area, severe backlog, money spent on backlog, LED lighting. Ratio = total of the group / total expected from
sites of the same type and size (rates by type and third of floor area). 1 = like comparable sites. Intervals from trusts. A result counts if the
interval leaves out 1 in both years and in the same direction.
"Does well" = in the lowest third of electricity and of heat per floor area among comparable sites in both years.

    python who_does_well.py          writes results/experiments/estates/money/{who.csv,well.csv,neglect.csv}
"""

import sys

import numpy as np
import pandas as pd
from eric_money import EXT, OUT, ROOT, number, read, site

from sense_energy.config import INTERIM_DIR

PRIV = ROOT / "results/experiments/clinical_review/profiles/scenarios/private"
DRAWS = 1999
MEASURES = {  # name: (amount, base)
    "electricity": ("elec_all", "area"), "heat": ("heat_all", "area"), "energy cost": ("energy_gbp", "area"), "severe backlog": ("severe", "area"),
    "spending on backlog": ("backlog_spend", "area"), "spending per pound of backlog": ("backlog_spend", "backlog"), "floor area without LED": ("dark_area", "led_area"),
}  # fmt: skip


def table(y):
    d = site(y).merge(
        pd.read_parquet(INTERIM_DIR / f"eric_{y}_site.parquet").drop_duplicates("site_code")[
            [
                "site_code",
                "commissioning_region",
                "latitude",
                "longitude",
                "mean_build_year",
                "heat_pumps",
                "solar_consumed_kwh",
                "chp_elec_output_kwh",
                "exported_elec_kwh",
                "chp_gas_input_kwh",
                "steam_kwh",
                "hot_water_kwh",
                "oil_kwh",
                "renewable_heat_kwh",
            ]
        ],
        on="site_code",
        how="left",
    )
    d = d[d.kind.notna() & (d.area > 0)].copy()
    n = pd.read_parquet(PRIV / "places_neighbourhood.parquet")
    n = n.drop_duplicates("site_code")
    d = d.merge(
        n[["site_code", "imd_2km"]].rename(columns={"imd_2km": "imd"}), on="site_code", how="left"
    )
    c = (
        pd.read_parquet(PRIV / f"clusters_matrix_{y}.parquet")
        .drop_duplicates("site")
        .set_index("site")
    )
    d["beds"] = d.site_code.map(
        (
            (c["e_single rooms"] > c["e_single rooms"].min())
            | (c["e_inpatient meals"] > c["e_inpatient meals"].min())
        ).astype(float)
    )
    z = lambda k: d[k].fillna(0)  # noqa: E731
    d["elec_all"] = d.elec_kwh + z("chp_elec_output_kwh") - z("exported_elec_kwh")
    d["heat_all"] = (
        d.gas_kwh
        + z("oil_kwh")
        + z("steam_kwh")
        + z("hot_water_kwh")
        + z("renewable_heat_kwh")
        - z("chp_gas_input_kwh")
    )
    d["energy_gbp"] = d.elec_gbp + d.gas_gbp + d.other_gbp
    d["severe"], d["backlog"] = (
        d.backlog_high + d.backlog_significant,
        d[[f"backlog_{k}" for k in ("high", "significant", "moderate", "low")]].sum(axis=1),
    )
    led = d.led.between(0, 100)
    d["dark_area"], d["led_area"] = (
        np.where(led, d.area * (1 - d.led / 100), np.nan),
        np.where(led, d.area, np.nan),
    )
    elec, heat = d.elec_all / d.area, d.heat_all / d.area
    fine = elec.between(10, 500) & heat.between(10, 1500)
    d.loc[~fine, ["elec_all", "heat_all", "energy_gbp"]] = np.nan
    d["size"] = d.groupby("kind").area.transform(lambda v: pd.qcut(v, 3, labels=False))
    return d.reset_index(drop=True)


def traits(d):
    region, t = d.commissioning_region.astype(str).str.upper(), d.tenure.astype(str)
    old = d.mean_build_year
    return {
        "London": region.str.startswith("LONDON"), "North": region.str.contains("NORTH"), "South": region.str.contains("SOUTH"), "Midlands and East": region.str.contains("MIDLANDS|EAST OF"),
        "built before 1965": old < 1965, "built since 2000": old >= 2000, "PFI": t.str.contains("PFI"), "leased": t.str.contains("ease"), "most deprived fifth": d.imd >= d.imd.quantile(0.8), "least deprived fifth": d.imd <= d.imd.quantile(0.2),
        "CHP": d.chp, "heat pump": d.heat_pumps > 0, "solar panels": d.solar_consumed_kwh > 0, "LED above 80%": d.led >= 80, "inpatient type without beds": (d.beds == 0) & d.kind.isin(["community", "mental health"]),
        "acute": d.kind.eq("acute"), "community": d.kind.eq("community"), "mental health": d.kind.eq("mental health"), "non-inpatient": d.kind.eq("non-inpatient"),
    }  # fmt: skip


def trust_draws(trust, seed=20261228):
    code, names = pd.factorize(trust)
    w = np.random.default_rng(seed).exponential(size=(DRAWS + 1, len(names)))
    w[0] = 1
    return w[:, code]


def who():
    rows = []
    for y in ("2024_25", "2025_26"):
        d = table(y)
        W = trust_draws(d.trust_code)
        for m, (a, b) in MEASURES.items():
            ok = d[a].notna() & (d[b] > 0)
            amount, base = d[a].where(ok, 0).to_numpy(float), d[b].where(ok, 0).to_numpy(float)
            for name, s in traits(d).items():
                s = s.fillna(False).to_numpy(bool) & ok.to_numpy()
                types = name in ("acute", "community", "mental health", "non-inpatient")
                cell = (
                    np.zeros(len(d), int)
                    if types
                    else pd.factorize(d.kind.astype(str) + d["size"].astype(str))[0]
                )
                C = np.eye(cell.max() + 1)[cell]
                rate = (W * amount) @ C / np.maximum((W * base) @ C, 1e-9)
                expected = ((W * (base * s)) @ C * rate).sum(1)
                r = (W @ (amount * s)) / np.maximum(expected, 1e-9)
                rows.append(
                    (
                        y,
                        m,
                        name,
                        int(s.sum()),
                        d.trust_code[s].nunique(),
                        r[0],
                        *np.percentile(r[1:], [2.5, 97.5]),
                    )
                )
    t = pd.DataFrame(
        rows, columns=["year", "measure", "group", "sites", "trusts", "ratio", "lo", "hi"]
    )
    side = np.where(t.lo > 1, 1, np.where(t.hi < 1, -1, 0))
    t["both_years"] = (
        t.assign(s=side).groupby(["measure", "group"]).s.transform(lambda v: abs(v.sum()) == 2)
    )
    return t


def well():
    """Sites that do well in both years: how often, and which traits go with it."""
    a, b = (table(y) for y in ("2024_25", "2025_26"))
    flags = []
    for d in (a, b):
        r = {}
        for k in ("elec_all", "heat_all"):
            v = np.log((d[k] / d.area).where(d[k] > 0))
            r[k] = v.groupby(d.kind.astype(str) + d["size"].astype(str)).rank(pct=True)
        flags.append(
            pd.DataFrame(
                dict(
                    site_code=d.site_code,
                    low=(r["elec_all"] <= 1 / 3) & (r["heat_all"] <= 1 / 3),
                    high=(r["elec_all"] > 2 / 3) & (r["heat_all"] > 2 / 3),
                    ok=r["elec_all"].notna() & r["heat_all"].notna(),
                )
            ).drop_duplicates("site_code")
        )
    m = b.merge(flags[0], on="site_code").merge(flags[1], on="site_code", suffixes=("_1", "_2"))
    m = m[m.ok_1 & m.ok_2].reset_index(drop=True)
    good, bad = (m.low_1 & m.low_2).to_numpy(float), (m.high_1 & m.high_2).to_numpy(float)
    W = trust_draws(m.trust_code)
    print(
        "sites",
        len(m),
        "well in both years",
        100 * good.mean().round(3),
        "high in both years",
        100 * bad.mean().round(3),
        "; among those well in the first year",
        100 * (m.low_1 & m.low_2).sum() / m.low_1.sum(),
    )
    rows = []
    for name, s in traits(m).items():
        s = s.fillna(False).to_numpy(float)
        for what, v in (("does well", good), ("uses much", bad)):
            r = (W @ (v * s)) / np.maximum(W @ s, 1e-9) - (W @ (v * (1 - s))) / np.maximum(
                W @ (1 - s), 1e-9
            )
            rows.append(
                (
                    what,
                    name,
                    int(s.sum()),
                    100 * v[s > 0].mean(),
                    100 * r[0],
                    *np.percentile(100 * r[1:], [2.5, 97.5]),
                )
            )
    # Does doing well follow the trust? Share of pairs within trusts, against chance.
    code = pd.factorize(m.trust_code)[0]
    others = np.array(
        [
            (
                np.delete(
                    good[code == code[i]], np.flatnonzero(np.flatnonzero(code == code[i]) == i)
                ).mean()
                if (code == code[i]).sum() > 1
                else np.nan
            )
            for i in range(len(m))
        ]
    )
    k = np.isfinite(others)
    print(
        "correlation with the other sites of the trust",
        np.corrcoef(good[k], others[k])[0, 1].round(2),
    )
    return pd.DataFrame(rows, columns=["what", "group", "sites", "share", "difference", "lo", "hi"])


def neglect():
    """Money spent on backlog against the size of the backlog, and what became of the backlog one year later."""
    a, b = (
        table(y).drop_duplicates("site_code").set_index("site_code") for y in ("2024_25", "2025_26")
    )
    d = a.join(b[["backlog", "severe", "backlog_spend"]], rsuffix="_next", how="inner")
    d = d[(d.backlog > 0) & (d.backlog_next > 0)]
    d["severity"] = (
        pd.qcut(
            d.severe / d.area, 4, labels=["lowest", "second", "third", "highest"], duplicates="drop"
        )
        if (d.severe > 0).mean() > 0.75
        else pd.cut(
            (d.severe / d.area).rank(pct=True),
            [0, 0.25, 0.5, 0.75, 1],
            labels=["lowest", "second", "third", "highest"],
        )
    )
    g = d.groupby("severity", observed=True)
    return pd.DataFrame(
        dict(
            sites=g.size(),
            area_m2=g.area.sum(),
            severe_m=g.severe.sum() / 1e6,
            backlog_m=g.backlog.sum() / 1e6,
            spend_m=g.backlog_spend.sum() / 1e6,
            spend_share=100 * g.backlog_spend.sum() / g.backlog.sum(),
            no_spend=100 * g.backlog_spend.apply(lambda v: (v == 0).mean()),
            change=100 * (g.backlog_next.sum() / g.backlog.sum() - 1),
        )
    ).reset_index()


if __name__ == "__main__":
    assert EXT and number and read and sys
    pd.set_option("display.width", 230, "display.max_rows", 400)
    t = who()
    t.to_csv(OUT / "who.csv", index=False)
    s = t.assign(
        v=[
            f"{r:.2f} [{lo:.2f},{h:.2f}]{'*' if k else ''}"
            for r, lo, h, k in zip(t.ratio, t.lo, t.hi, t.both_years, strict=False)
        ]
    )
    print(
        s[s.year.eq("2025_26")]
        .pivot(index="group", columns="measure", values="v")
        .reindex(t.group.unique())[list(MEASURES)]
        .to_string()
    )
    print(
        t[t.year.eq("2025_26") & t.measure.eq("electricity")][
            ["group", "sites", "trusts"]
        ].T.to_string()
    )
    for name, f in (("well", well), ("neglect", neglect)):
        x = f()
        x.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n{name}\n{x.round(2).to_string(index=False)}")

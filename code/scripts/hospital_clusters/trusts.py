"""The same search for clusters among NHS trusts, with KH03 beds and the trust table of ERIC.

Trusts other than ambulance trusts with KH03 beds. Variables: beds per floor area, occupancy, day-case share and mix of
sectors and specialties (KH03; sectors and specialties end in June 2024, beds and occupancy are means over the
financial year); mix of site types, investment, managers, fires and alarms (ERIC trust table); area-weighted means of
the site variables. Each trust is one unit, so the copula null has no level within trusts.
Writes clusters/trust_existence.csv and private/clusters_trusts_{year}.parquet.
"""

import numpy as np
import pandas as pd
from existence import KS, components, copula, measure, number
from joblib import Parallel, delayed
from matrix import INTERIM, OUT, PRIV, SPREAD, YEARS, eric, log, standard
from sklearn.cluster import AgglomerativeClustering as Agg
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.mixture import GaussianMixture

FY = {"2025_26": ("2025-04-01", "2026-04-01"), "2024_25": ("2024-04-01", "2025-04-01")}
MIX = {
    "surgery": lambda s: s.between(100, 199),
    "medicine": lambda s: s.between(300, 399),
    "elderly care": lambda s: s.eq(430),
    "children": lambda s: s.between(420, 429) | s.eq(171),
    "maternity": lambda s: s.between(500, 502),
    "psychiatry": lambda s: s.between(700, 715),
    "cancer": lambda s: s.isin([370, 800]),
}


def varied(X):
    """Columns that at least 3% of trusts report with another value than the most frequent one."""
    return X.apply(
        lambda v: v.notna().mean() > 0.5 and v.value_counts(normalize=True).iloc[0] < 0.97
    )


def beds(year):
    k = pd.read_parquet(INTERIM / "kh03_quarterly_2024_26.parquet")
    a, b = FY[year]
    k = k[(k.quarter_end >= a) & (k.quarter_end < b)]
    k = k.groupby(["ods_code", "sector"])[["available", "occupied"]].mean().unstack()
    t = pd.DataFrame({"beds": k["available"]["Total"], "occupied": k["occupied"]["Total"]})
    t = t[t.beds > 0]
    t["k_occupancy"] = t.occupied / t.beds
    t["k_general and acute share"] = k["available"]["General & Acute"] / t.beds
    s = pd.read_parquet(INTERIM / "kh03_occupied_by_specialty.parquet")
    s = (
        s[s.quarter_end >= "2023-07-01"]
        .groupby(["ods_code", "specialty"])[["overnight", "day_only"]]
        .mean()
    )
    s = s.fillna(0).reset_index()
    total = s.groupby("ods_code").overnight.sum()
    day = s.groupby("ods_code").day_only.sum()
    t["k_day-case share"] = day / (day + total).where(lambda v: v > 0)
    p = s.overnight / s.ods_code.map(total)
    t["k_concentration of specialties"] = (p**2).groupby(s.ods_code).sum()
    for name, f in MIX.items():
        t["k_" + name] = p.where(f(s.specialty), 0).groupby(s.ods_code).sum()
    return t


def table(year):
    y = eric.YEARS[year]
    r = pd.read_csv(
        eric._path("trust", year),
        low_memory=False,
        encoding=y["encoding"],
        header=y.get("header", 0),
    )
    r = eric.normalise_columns(r)
    r.index = r["Trust Code"].str.strip()
    x = lambda c: eric._num(r[c]).fillna(0)  # noqa: E731
    s = pd.read_parquet(PRIV / f"clusters_matrix_{year}.parquet")
    a = s.groupby("trust").gia.sum()
    t = beds(year).join(a.rename("gia"), how="inner")
    t["trust_type"] = r["Trust Type"].reindex(t.index)
    t["region"] = r["Commissioning Region"].reindex(t.index)
    t = t[t.trust_type.ne("AMBULANCE") & t.trust_type.notna()]
    t["t_floor area"], t["t_beds per m2"] = np.log(t.gia), np.log(t.beds / t.gia)
    n = s.groupby("trust").size().reindex(t.index)
    t["t_area per site"] = np.log(t.gia / n)
    for g, name in ((0, "acute"), (2, "other clinical")):
        t[f"t_area share {name}"] = (
            s.gia.where(s.group.eq(g), 0).groupby(s.trust).sum() / a
        ).reindex(t.index)
    per = {
        "energy managers": "Energy managers (WTE)",
        "waste managers": "Waste managers (WTE)",
        "investment in new buildings": "Capital investment for new build (£)",
        "investment in existing buildings": "Capital investment for changing/improving existing buildings (£)",
        "investment in upkeep": "Capital investment for maintaining (lifecycle) existing buildings (£)",
        "investment in equipment": "Capital investment for equipment (£)",
        "retail income": "Contribution to costs from areas leased out for retail sales (£)",
        "parking income": "Income from car parking - patients and visitors (£)",
        "fires": "Fires recorded (No.)",
        "false alarms": "False alarms - No call out (No.)",
    }
    for name, c in per.items():
        if c in r:
            t["t_" + name] = log(x(c).reindex(t.index) / t.gia)
    outside = [c for c in r if c.startswith("Private sector funding") or c.startswith("Charity")]
    if outside:
        t["t_outside funding"] = sum(x(c) for c in outside).reindex(t.index).gt(0).astype(float)
    t["t_own subsidiary for estates"] = (
        x("Estates and Facilities staff employed by an NHS wholly owned subsidiary company (WTE)")
        .reindex(t.index).gt(0).astype(float)
    )  # fmt: skip
    # Area-weighted means of the site variables that are not already counted above.
    skip = SPREAD + [
        "floor area",
        "single rooms",
        "inpatient meals",
        "laundry",
        "catering staff",
        "porters",
    ]
    for c in [c for c in s if c.startswith("e_") and c[2:] not in skip]:
        w = s.gia.where(s[c].notna(), 0)
        t["s_" + c[2:]] = (
            (s[c].fillna(0) * w).groupby(s.trust).sum()
            / w.groupby(s.trust).sum().where(lambda v: v > 0)
        ).reindex(t.index)
    use = s.o_elec * s.gia
    ok = s.o_elec.notna()
    t["o_elec"] = (
        use[ok].groupby(s.trust[ok]).sum() / s.gia[ok].groupby(s.trust[ok]).sum()
    ).reindex(t.index)
    ok = s.o_heat.notna()
    t["o_heat"] = (
        (s.o_heat * s.gia)[ok].groupby(s.trust[ok]).sum() / s.gia[ok].groupby(s.trust[ok]).sum()
    ).reindex(t.index)
    t["o_overheating"] = (s.gia.where(s.o_overheating > 0, 0).groupby(s.trust).sum() / a).reindex(
        t.index
    )
    return t


def matrix(year, families=("k_", "t_", "s_")):
    t = table(year)
    X = t[[c for c in t if c.startswith(families)]]
    keep = X.isna().mean(axis=1) <= 0.2
    X = X[keep].loc[:, varied(X[keep])]
    return t[keep], X


def main():
    rows = []
    for year in YEARS:
        whole, _ = matrix(year)
        whole.to_parquet(PRIV / f"clusters_trusts_{year}.parquet")
        kinds = {
            "all trusts": whole.index,
            "acute trusts": whole.index[whole.trust_type.str.startswith("ACUTE")],
        }
        for name, members in kinds.items():
            for label, families in (
                ("KH03 and ERIC", ("k_", "t_", "s_")),
                ("KH03 beds only", ("k_",)),
            ):
                t, X = matrix(year, families)
                t, X = t[t.index.isin(members)], X[X.index.isin(members)]
                X = X.loc[:, varied(X)]
                Z, gap = standard(X)
                g = np.arange(len(Z))
                rng = np.random.default_rng(1)
                q = number(Z, rng)
                row, lab, h = measure(Z, g, q, 0, 30, True)
                draw, error = copula(Z, g, rng)
                null = pd.DataFrame(
                    Parallel(2)(
                        delayed(measure)(draw(np.random.default_rng(100 + s)), g, q, s)
                        for s in range(100)
                    )
                )
                P, _ = components(Z, q)
                info = dict(
                    year=year,
                    population=name,
                    variables_from=label,
                    trusts=len(t),
                    variables=X.shape[1],
                    components=q,
                    correlation_error=error,
                )
                for k, v in row.items():
                    n = null[k]
                    rows.append(
                        info
                        | dict(
                            measure=k,
                            observed=v,
                            null_mean=n.mean(),
                            null_lo=n.quantile(0.025),
                            null_hi=n.quantile(0.975),
                            p=(1 + (n >= v - 1e-9).sum()) / (1 + len(n)),
                        )
                    )
                for k in KS:
                    rows.append(
                        info
                        | dict(
                            measure=f"ARI k-means and ward {k}",
                            observed=ari(lab[k], Agg(k).fit(P).labels_),
                        )
                    )
                    mix = (
                        GaussianMixture(k, reg_covar=1e-2, n_init=3, random_state=0)
                        .fit(P)
                        .predict(P)
                    )
                    rows.append(
                        info
                        | dict(measure=f"ARI k-means and mixture {k}", observed=ari(lab[k], mix))
                    )
                    rows.append(
                        info
                        | dict(
                            measure=f"ARI k-means and trust type {k}",
                            observed=ari(lab[k], t.trust_type),
                        )
                    )
                f = pd.DataFrame(rows)
                f = f[(f.year == year) & (f.population == name) & (f.variables_from == label)]
                print(info)
                print(
                    f[["measure", "observed", "null_mean", "null_lo", "null_hi", "p"]]
                    .round(3)
                    .to_string(index=False),
                    flush=True,
                )
                pd.DataFrame(rows).to_csv(
                    OUT / "trust_existence.csv", index=False, float_format="%.5g"
                )
                for k in (2, 3, 4):
                    print(
                        k, np.bincount(lab[k]), pd.crosstab(t.trust_type, lab[k]).to_dict("index")
                    )


if __name__ == "__main__":
    main()

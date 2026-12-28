"""Do the groups come back? Agreement (adjusted Rand index) of the national and the within-group solutions between years,
between methods and between sets of variables, for the numbers of clusters that existence.py examines.

Rows: other year (learned separately in 2024/25 and 2025/26, same sites); other scaling (normal scores of ranks);
without the variables that only inpatients create (rooms, meals, laundry, catering, isolation). 95% intervals from
resampled trusts. The three national clusters are described in clusters/national_clusters.csv.
Writes clusters/stability.csv.
"""

import warnings

import numpy as np
import pandas as pd
from existence import POPULATIONS, components, km, number, refits, silhouette_score, strength
from matrix import OUT, YEARS, sites, standard
from scipy.stats import norm, rankdata
from sklearn.metrics import adjusted_rand_score as ari

warnings.filterwarnings("ignore")
BEDS = ["single rooms", "isolation rooms", "inpatient meals", "food cost per meal", "laundry", "catering staff", "porters", "en-suite share of single rooms", "digital meal orders", "kitchen on site", "laundry on site"]  # fmt: skip


def solve(Z, ks, seed=1):
    P, _ = components(Z, number(Z, np.random.default_rng(seed)))
    return {k: km(P, k, n=20).labels_ for k in ks}, P


def scores(X):
    Z, _ = standard(X)
    Z = np.stack([norm.ppf((rankdata(c) - 0.5) / len(c)) for c in Z.T], 1)
    return (Z - Z.mean(0)) / Z.std(0)


def interval(a, b, g, draws=499):
    rng = np.random.default_rng(0)
    where = [np.flatnonzero(g == u) for u in np.unique(g)]
    v = [
        ari(a[i], b[i])
        for i in (
            np.concatenate([where[j] for j in rng.choice(len(where), len(where))])
            for _ in range(draws)
        )
    ]
    return np.quantile(v, (0.025, 0.975))


def describe():
    """The three national clusters: size, official groups, medians, share of sites in trusts with one cluster only."""
    from hypotheses import without_beds
    from metered import national

    out = []
    for year in YEARS:
        d, _ = national(year)
        d["no beds"] = without_beds(d)
        for c, name in enumerate(
            ("without inpatients", "small, with inpatients", "large hospitals")
        ):
            k = d[d.cluster.eq(c)]
            out.append(
                dict(
                    year=year,
                    cluster=name,
                    sites=len(k),
                    trusts=k.trust.nunique(),
                    acute=k.group.eq(0).sum(),
                    other_inpatient=k.group.eq(1).sum(),
                    other_clinical=k.group.eq(2).sum(),
                    without_rooms_and_meals_pct=100 * k["no beds"].mean(),
                    median_area_m2=k.gia.median(),
                    median_electricity_kwh_m2=k.o_elec.median(),
                    median_heat_kwh_m2=k.o_heat.median(),
                    overheating_pct=100 * (k.o_overheating > 0).mean(),
                    electrical_failure_pct=100 * k.o_electrical.mean(),
                )
            )
        m = d.group.eq(1)
        print(
            year,
            "official inpatient types in the cluster without inpatients",
            (d.cluster[m] == 0).mean().round(3),
            "agreement with the rule rooms or meals",
            ((d.cluster[m] == 0) == d["no beds"][m]).mean().round(3),
        )
    t = pd.DataFrame(out)
    t.to_csv(OUT / "national_clusters.csv", index=False, float_format="%.4g")
    print(t.round(1).to_string(index=False))


def main():
    describe()
    rows, ks = [], range(2, 7)
    for name, groups in POPULATIONS.items():
        S = {}
        for year in YEARS:
            d, X = sites(year, groups=groups)
            Z, _ = standard(X)
            S[year] = d, X, *solve(Z, ks)
        d, X, L, P = S[YEARS[0]]
        g = pd.factorize(d.trust)[0]
        for k in ks:
            a, b = (S[y][0][["site", "trust"]].assign(c=S[y][2][k]) for y in YEARS)
            m = a.merge(b, on="site")
            t = pd.factorize(m.trust_x)[0]
            lo, hi = interval(m.c_x.to_numpy(), m.c_y.to_numpy(), t)
            rows.append(
                dict(
                    population=name,
                    clusters=k,
                    comparison="other year",
                    sites=len(m),
                    ari=ari(m.c_x, m.c_y),
                    lo95=lo,
                    hi95=hi,
                )
            )
        N, _ = solve(scores(X), ks)
        B = X[[c for c in X if c[2:] not in BEDS]]
        Zb, _ = standard(B)
        W, Pb = solve(Zb, ks)
        q = Pb.shape[1]
        rng = np.random.default_rng(0)
        for k in ks:
            for label, o in (("other scaling", N[k]), ("without inpatient variables", W[k])):
                lo, hi = interval(L[k], o, g)
                rows.append(
                    dict(
                        population=name,
                        clusters=k,
                        comparison=label,
                        sites=len(d),
                        ari=ari(L[k], o),
                        lo95=lo,
                        hi95=hi,
                    )
                )
            rows.append(
                dict(
                    population=name,
                    clusters=k,
                    comparison="prediction strength without inpatient variables",
                    sites=len(d),
                    ari=strength(Zb, g, k, q, rng),
                )
            )
            r = refits(Zb, g, k, q, W[k], rng, 30)
            rows.append(
                dict(
                    population=name,
                    clusters=k,
                    comparison="refits without inpatient variables",
                    sites=len(d),
                    ari=r.mean(),
                    lo95=np.quantile(r, 0.025),
                    hi95=np.quantile(r, 0.975),
                )
            )
            rows.append(
                dict(
                    population=name,
                    clusters=k,
                    comparison="silhouette without inpatient variables",
                    sites=len(d),
                    ari=silhouette_score(Pb, W[k]),
                )
            )
        t = pd.DataFrame(rows)
        print(
            t[t.population.eq(name)]
            .pivot_table(index="comparison", columns="clusters", values="ari")
            .round(2)
            .to_string(),
            flush=True,
        )
    t.to_csv(OUT / "stability.csv", index=False, float_format="%.4g")


if __name__ == "__main__":
    main()

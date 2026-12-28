"""Four hypotheses that the search for clusters suggests, each tested in two or three returns.

1 beds       official inpatient types hold sites without rooms and meals; they use energy like clinics
2 age        newer buildings use more electricity and less heat, also between sites of one trust
3 signature  what a site uses and reports follows the other sites of its trust, not its neighbours from other trusts
4 occupancy  acute trusts with fuller beds use more electricity per m2, also as a change between two years

Controls: official site type, floor area (and its square), and where stated trust or region. Standard errors cluster on
trusts. Writes clusters/hypotheses.csv.
"""

import warnings

import numpy as np
import pandas as pd
from matrix import INTERIM, OUT, PRIV, TYPES, YEARS, build, positions
from national import fit

warnings.filterwarnings("ignore")
ROWS = []
RNG = np.random.default_rng(0)
DRAWS = 1999


def add(test, year, sample, measure, value, lo=np.nan, hi=np.nan, n=0, trusts=0, p=np.nan):
    ROWS.append(
        dict(
            test=test,
            year=year,
            sample=sample,
            measure=measure,
            value=value,
            lo95=lo,
            hi95=hi,
            sites=n,
            trusts=trusts,
            p=p,
        )
    )


def controls(d, kind="type9", region=False):
    s = np.log(d.gia).to_numpy()
    s = (s - s.mean()) / s.std()
    X = [np.ones(len(d)), s, s**2]
    X += [(d[kind] == k).to_numpy(float) for k in sorted(d[kind].unique())[1:]]
    if region:
        X += [(d.region == k).to_numpy(float) for k in sorted(d.region.unique())[1:]]
    return np.stack(X, 1)


def within(v, g):
    v = np.asarray(v, float)
    m = pd.DataFrame(v).groupby(g).transform("mean").to_numpy()
    return (v - m.reshape(v.shape)) if v.ndim > 1 else v - m[:, 0]


def pct(b, s):
    return [100 * (np.exp(q) - 1) for q in (b, b - 1.96 * s, b + 1.96 * s)]


def without_beds(d):
    low = lambda c: d["e_" + c] <= d["e_" + c].min() + 1e-9  # noqa: E731
    return (low("single rooms") & low("inpatient meals")).to_numpy()


def share(m, g):
    """Share and interval from resampled trusts."""
    t = pd.DataFrame(dict(m=m, n=1.0)).groupby(np.asarray(g)).sum().to_numpy()
    b = RNG.exponential(size=(DRAWS, len(t))) @ t
    return 100 * np.mean(m), *np.quantile(100 * b[:, 0] / b[:, 1], (0.025, 0.975))


def beds(D):
    for year, d in D.items():
        no = without_beds(d)
        for name, m in (
            ("other inpatient", d.group.eq(1)),
            ("mental health", d.type.eq("mental health")),
            ("community", d.type.eq("community")),
        ):
            m = m.to_numpy()
            v, lo, hi = share(no[m].astype(float), d.trust[m])
            add(
                "beds",
                year,
                name,
                "sites without rooms and meals, %",
                v,
                lo,
                hi,
                m.sum(),
                d.trust[m].nunique(),
            )
        for out in ("elec", "heat"):
            y = np.log(d["o_" + out])
            # inpatient types with and without beds, and clinics, on one scale
            m = (d.group.ge(1) & y.notna()).to_numpy()
            k = d[m].reset_index(drop=True)
            kind = np.where(
                k.group.eq(2),
                "clinic",
                np.where(
                    without_beds(
                        k.assign(
                            **{
                                c: d[m][c].to_numpy()
                                for c in ("e_single rooms", "e_inpatient meals")
                            }
                        )
                    ),
                    "no beds",
                    "beds",
                ),
            )
            s = np.log(k.gia).to_numpy()
            s = (s - s.mean()) / s.std()
            R = np.stack(
                [(k.region == r).to_numpy(float) for r in sorted(k.region.unique())[1:]], 1
            )
            X = np.c_[np.ones(len(k)), kind == "beds", kind == "clinic", s, s**2, R].astype(float)
            b, se, _ = fit(X, y[m].to_numpy(), k.trust.to_numpy())
            add(
                "beds",
                year,
                "other inpatient",
                f"{out}: with beds against without, %",
                *pct(b[1], se[1]),
                int((kind != "clinic").sum()),
                k.trust.nunique(),
            )
            add(
                "beds",
                year,
                "clinics",
                f"{out}: clinics against inpatient types without beds, %",
                *pct(b[2], se[2]),
                int((kind != "beds").sum()),
                k.trust.nunique(),
            )
    a, b = (D[y].assign(no=without_beds(D[y])) for y in YEARS)
    m = a[a.group.eq(1)].merge(b[b.group.eq(1)], on="site")
    add(
        "beds",
        "both",
        "other inpatient",
        "same answer in both years, %",
        *share((m.no_x == m.no_y).astype(float), m.trust_x),
        len(m),
        m.trust_x.nunique(),
    )


def age(D):
    for year, d in D.items():
        for g, name in (
            (None, "all clinical sites"),
            (0, "acute"),
            (1, "other inpatient"),
            (2, "other clinical"),
        ):
            for out in ("elec", "heat"):
                m = d["o_" + out].notna() & d["e_mean building year"].notna()
                m &= True if g is None else d.group.eq(g)
                k = d[m].reset_index(drop=True)
                k["no"] = without_beds(k) if g is None else 0
                y, a = np.log(k["o_" + out]).to_numpy(), (k["e_mean building year"] / 10).to_numpy()
                X = np.c_[controls(k, region=True), k["e_inpatient meals"], k["n_CHP"]]
                b, se, _ = fit(np.c_[X, a - a.mean()], y, k.trust.to_numpy())
                add(
                    "age",
                    year,
                    name,
                    f"{out}: per decade newer, %",
                    *pct(b[-1], se[-1]),
                    len(k),
                    k.trust.nunique(),
                )
                pfi = k["e_PFI or LIFT"].to_numpy()
                b, se, _ = fit(np.c_[X, pfi, k["e_leased"], a - a.mean()], y, k.trust.to_numpy())
                add(
                    "age",
                    year,
                    name,
                    f"{out}: per decade newer, tenure held fixed, %",
                    *pct(b[-1], se[-1]),
                    len(k),
                    k.trust.nunique(),
                )
                Q = k[["e_water", "e_clinical waste", "e_domestic waste", "e_cleaning staff"]]
                f = Q.notna().all(axis=1).to_numpy()
                b, se, _ = fit(np.c_[X, Q, a - a.mean()][f], y[f], k.trust[f].to_numpy())
                add(
                    "age",
                    year,
                    name,
                    f"{out}: per decade newer, activity held fixed, %",
                    *pct(b[-1], se[-1]),
                    int(f.sum()),
                    k.trust[f].nunique(),
                )
                if out == "elec":
                    f = (k.o_heat.gt(50) & k["n_heat pumps"].eq(0)).to_numpy()
                    b, se, _ = fit(np.c_[X, a - a.mean()][f], y[f], k.trust[f].to_numpy())
                    add(
                        "age",
                        year,
                        name,
                        f"{out}: per decade newer, only sites heated by fuel, %",
                        *pct(b[-1], se[-1]),
                        int(f.sum()),
                        k.trust[f].nunique(),
                    )
                f = k.trust.map(k.trust.value_counts()).gt(1).to_numpy()
                W = within(np.c_[X[:, 1:], a], k.trust)[f]
                b, se, _ = fit(W, within(y, k.trust)[f], k.trust[f].to_numpy())
                add(
                    "age",
                    year,
                    name,
                    f"{out}: per decade newer, between sites of one trust, %",
                    *pct(b[-1], se[-1]),
                    int(f.sum()),
                    k.trust[f].nunique(),
                )
        m = d.o_elec.notna() & d.o_heat.notna() & d["e_mean building year"].notna()
        k = d[m].reset_index(drop=True)
        a = (k["e_mean building year"] / 10).to_numpy()
        X = np.c_[controls(k, region=True), k["e_inpatient meals"], k["n_CHP"], a - a.mean()]
        for name, y in (
            ("electricity share of energy", 100 * k.o_elec / (k.o_elec + k.o_heat)),
            ("energy", None),
        ):
            if y is None:
                b, se, _ = fit(X, np.log(k.o_elec + k.o_heat).to_numpy(), k.trust.to_numpy())
                add(
                    "age",
                    year,
                    "all clinical sites",
                    "electricity and heat together: per decade newer, %",
                    *pct(b[-1], se[-1]),
                    len(k),
                    k.trust.nunique(),
                )
            else:
                b, se, _ = fit(X, y.to_numpy(), k.trust.to_numpy())
                add(
                    "age",
                    year,
                    "all clinical sites",
                    f"{name}: per decade newer, points",
                    b[-1],
                    b[-1] - 1.96 * se[-1],
                    b[-1] + 1.96 * se[-1],
                    len(k),
                    k.trust.nunique(),
                )


def older_return():
    """The return of 2023/24 with fewer controls: official type, floor area, region."""
    d = pd.read_parquet(INTERIM / "eric_2023_24_site.parquet")
    d = d[d.site_type.isin(TYPES) & (d.gia_m2 > 0) & (d.elec_kwh > 0) & d.mean_build_year.notna()]
    d = d.rename(columns={"gia_m2": "gia", "site_type": "type9", "commissioning_region": "region"})
    for out, use in (
        ("elec", d.elec_kwh),
        ("heat", d.fossil_heat_kwh + d.steam_kwh.fillna(0) + d.hot_water_kwh.fillna(0)),
    ):
        y = use / d.gia
        # Sites with CHP are left out: this return has no output of the units.
        k = d[y.between(10, 500 if out == "elec" else 1500) & ~d.chp_units.gt(0)].reset_index(
            drop=True
        )
        v = np.log(y[y.between(10, 500 if out == "elec" else 1500) & ~d.chp_units.gt(0)]).to_numpy()
        a = k.mean_build_year.clip(1900).to_numpy() / 10
        b, se, _ = fit(np.c_[controls(k, region=True), a - a.mean()], v, k.trust_code.to_numpy())
        add(
            "age",
            "2023_24",
            "sites without CHP",
            f"{out}: per decade newer, %",
            *pct(b[-1], se[-1]),
            len(k),
            k.trust_code.nunique(),
        )


def others(e, g):
    """Mean of the other sites of the same trust; NaN for single sites."""
    s = pd.Series(e).groupby(np.asarray(g))
    n = s.transform("size").to_numpy()
    return np.where(n > 1, (s.transform("sum").to_numpy() - e) / np.maximum(n - 1, 1), np.nan)


def neighbours(e, g, lat, lon, k):
    """Mean of the k nearest sites that belong to other trusts."""
    c = np.cos(np.radians(52.5))
    q = np.hypot(lat[:, None] - lat, c * (lon[:, None] - lon)) * 111.2
    q[g[:, None] == g] = np.inf
    i = np.argsort(q, 1)[:, :k]
    return e[i].mean(1), np.take_along_axis(q, i, 1).mean(1)


def between(e, g):
    """Share of the variance between trusts (method of moments)."""
    n = np.bincount(g)
    m = np.bincount(g, e) / n
    w = ((e - m[g]) ** 2).sum() / (len(e) - len(n))
    b = (n * (m - e.mean()) ** 2).sum() / (len(n) - 1)
    n0 = (len(e) - (n**2).sum() / len(e)) / (len(n) - 1)
    return 100 * (b - w) / n0 / ((b - w) / n0 + w)


def signature(D):
    summer = pd.read_parquet(
        INTERIM / "weather_daily.parquet", columns=["site_code", "date", "t_max"]
    )
    for year, d in D.items():
        y0 = int(year[:4])
        w = summer[summer.date.between(f"{y0}-06-01", f"{y0}-08-31")]
        w = w.groupby("site_code").t_max.apply(lambda v: (v > 25).sum()).rename("hot")
        p = (
            pd.read_parquet(
                INTERIM / "eric_2024_25_site.parquet",
                columns=["site_code", "latitude", "longitude"],
            )
            .drop_duplicates("site_code")
            .set_index("site_code")
            .join(w, how="inner")
            .dropna()
        )
        cases = {
            "electricity": (np.log(d.o_elec), None),
            "heat": (np.log(d.o_heat), None),
            "overheating": ((d.o_overheating > 0).astype(float).where(d.o_overheating.notna()), 2),
            "electrical failure": (d.o_electrical, 2),
            "building year": (d["e_mean building year"], 2),
        }
        for name, (y, top) in cases.items():
            m = (y.notna() & d.latitude.notna()).to_numpy()
            if top:  # wards only
                m &= d.group.lt(top).to_numpy() & (~without_beds(d) | d.group.eq(0).to_numpy())
            k = d[m].reset_index(drop=True)
            v = y[m].to_numpy(float)
            X = (
                np.c_[controls(k), k["e_inpatient meals"]]
                if name == "building year"
                else np.c_[
                    controls(k),
                    k["e_inpatient meals"],
                    k["e_mean building year"].fillna(k["e_mean building year"].mean()) / 10,
                ]
            )
            e = fit(X, v, k.trust.to_numpy())[2]
            g = pd.factorize(k.trust)[0]
            A = others(e, g)
            ok = np.isfinite(A)
            size = int(np.median(np.bincount(g)[g][ok]) - 1)
            B, far = neighbours(e, g, k.latitude.to_numpy(), k.longitude.to_numpy(), max(size, 3))
            Q = np.c_[np.ones(ok.sum()), A[ok] / A[ok].std(), B[ok] / B[ok].std()]
            b, se, _ = fit(Q, e[ok] / e[ok].std(), g[ok])
            for j, label in ((1, "other sites of the trust"), (2, "nearest sites of other trusts")):
                add(
                    "signature",
                    year,
                    name,
                    f"correlation with {label}",
                    b[j],
                    b[j] - 1.96 * se[j],
                    b[j] + 1.96 * se[j],
                    int(ok.sum()),
                    len(set(g[ok])),
                )
            v0 = between(e, g)
            null = [between(RNG.permutation(e), g) for _ in range(999)]
            t = np.unique(g)
            bs = []
            where = [np.flatnonzero(g == u) for u in t]
            for _ in range(499):
                pick = RNG.choice(len(t), len(t))
                ix = [where[i] for i in pick]
                bs.append(
                    between(
                        e[np.concatenate(ix)], np.repeat(np.arange(len(ix)), [len(i) for i in ix])
                    )
                )
            add(
                "signature",
                year,
                name,
                "variance between trusts, %",
                v0,
                *np.quantile(bs, (0.025, 0.975)),
                len(e),
                len(t),
                (1 + sum(n >= v0 for n in null)) / 1000,
            )
            add(
                "signature",
                year,
                name,
                "variance between trusts by chance, 97.5th percentile, %",
                np.quantile(null, 0.975),
                n=len(e),
                trusts=len(t),
            )
            if name == "overheating":
                c = np.cos(np.radians(52.5))
                q = np.hypot(
                    k.latitude.to_numpy()[:, None] - p.latitude.to_numpy(),
                    c * (k.longitude.to_numpy()[:, None] - p.longitude.to_numpy()),
                )
                hot = p.hot.to_numpy()[np.argsort(q, 1)[:, :3]].mean(1)
                add(
                    "signature",
                    year,
                    name,
                    "summer days above 25 °C, mean",
                    hot.mean(),
                    *np.quantile(hot, (0.025, 0.975)),
                    len(k),
                    len(t),
                )
                b, se, _ = fit(np.c_[X, hot / 10], v, k.trust.to_numpy())
                add(
                    "signature",
                    year,
                    name,
                    "report per ten more days above 25 °C, points",
                    100 * b[-1],
                    100 * (b[-1] - 1.96 * se[-1]),
                    100 * (b[-1] + 1.96 * se[-1]),
                    len(k),
                    len(t),
                )
                r = pd.DataFrame(dict(t=k.trust, v=v)).groupby("t").v.agg(["mean", "size"])
                r = r[r["size"] >= 3]
                add(
                    "signature",
                    year,
                    name,
                    "trusts with three or more wards sites in which none reports, %",
                    100 * (r["mean"] == 0).mean(),
                    n=int(r["size"].sum()),
                    trusts=len(r),
                )
                add(
                    "signature",
                    year,
                    name,
                    "trusts with three or more wards sites in which all report, %",
                    100 * (r["mean"] == 1).mean(),
                    n=int(r["size"].sum()),
                    trusts=len(r),
                )
                add(
                    "signature",
                    year,
                    name,
                    "sites with wards that report, %",
                    *share(v, k.trust),
                    len(k),
                    len(t),
                )


def occupancy():
    T = {y: pd.read_parquet(PRIV / f"clusters_trusts_{y}.parquet") for y in YEARS}
    for y, t in T.items():
        t = t[
            t.trust_type.str.startswith("ACUTE")
            & t.o_elec.notna()
            & (t["k_general and acute share"] > 0.3)
        ]
        X = np.c_[
            np.ones(len(t)),
            t["t_floor area"],
            t["t_area share acute"],
            t["s_mean building year"].fillna(t["s_mean building year"].mean()) / 10,
            (t.trust_type.eq("ACUTE - SPECIALIST")),
            (t.trust_type.eq("ACUTE - TEACHING")),
        ].astype(float)
        for _, c, unit in (
            ("occupancy", 100 * t.k_occupancy / 10, "per 10 points of occupancy"),
            ("beds", np.log(t.beds / t.gia) / np.log(1.1), "per 10% more beds per m2"),
        ):
            for out in ("elec", "heat"):
                b, se, _ = fit(
                    np.c_[X, c - c.mean()], np.log(t["o_" + out]).to_numpy(), np.arange(len(t))
                )
                add(
                    "occupancy",
                    y,
                    "acute trusts",
                    f"{out} {unit}, %",
                    *pct(b[-1], se[-1]),
                    len(t),
                    len(t),
                )
    a, b = (T[y] for y in YEARS)
    m = a.join(b, how="inner", lsuffix="_1", rsuffix="_0")
    m = m[
        m.trust_type_1.str.startswith("ACUTE")
        & (abs(np.log(m.gia_1 / m.gia_0)) < 0.05)
        & (m["k_general and acute share_1"] > 0.3)
    ]
    for out in ("elec", "heat"):
        dy = np.log(m[f"o_{out}_1"] / m[f"o_{out}_0"])
        keep = dy.abs() < 0.3
        dx = 10 * (m.k_occupancy_1 - m.k_occupancy_0)[keep]
        c, se, _ = fit(np.c_[np.ones(keep.sum()), dx], dy[keep].to_numpy(), np.arange(keep.sum()))
        add(
            "occupancy",
            "change",
            "acute trusts",
            f"{out} per 10 points of occupancy, %",
            *pct(c[1], se[1]),
            int(keep.sum()),
            int(keep.sum()),
        )
        dx = (np.log(m.occupied_1 / m.occupied_0) / np.log(1.1))[keep]
        c, se, _ = fit(np.c_[np.ones(keep.sum()), dx], dy[keep].to_numpy(), np.arange(keep.sum()))
        add(
            "occupancy",
            "change",
            "acute trusts",
            f"{out} per 10% more occupied beds, %",
            *pct(c[1], se[1]),
            int(keep.sum()),
            int(keep.sum()),
        )


def main():
    D = {y: positions(build(y)[0]) for y in YEARS}
    beds(D)
    age(D)
    older_return()
    signature(D)
    if all((PRIV / f"clusters_trusts_{y}.parquet").exists() for y in YEARS):
        occupancy()
    t = pd.DataFrame(ROWS)
    t.to_csv(OUT / "hypotheses.csv", index=False, float_format="%.5g")
    with pd.option_context(
        "display.width", 220, "display.max_rows", 400, "display.max_colwidth", 80
    ):
        print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

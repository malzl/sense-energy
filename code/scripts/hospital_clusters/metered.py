"""The 77 metered sites in the national clusters: do clusters explain anything about measured demand?

Every metered site with a return receives the cluster of the national solution (learned without energy variables).
Outcomes: response to heat and cold (% per deg C, shrunken), share of the load that runs at night, weekend against
working days, seven-day CRPS of Chronos-3 Large with meter readings alone. Load shapes come from the estimation period.
Writes private/clusters_metered.parquet (sites) and clusters/metered.csv (aggregates).
"""

import sys

import numpy as np
import pandas as pd
from existence import components, km, number
from matrix import OUT, PRIV, ROOT, build, sites, standard
from scipy.stats import rankdata

OUTCOMES = {"heat_eb": "response above 16 °C", "cold_eb": "response below 12 °C", "night": "night load", "weekend": "weekend load", "crps": "seven-day CRPS"}  # fmt: skip


def national(year, k=3):
    """Centres of the national solution, ordered: without inpatients, small with inpatients, large hospitals."""
    d, X = sites(year)
    Z, _ = standard(X)
    P, _ = components(Z, number(Z, np.random.default_rng(1)))
    lab = km(P, k).labels_
    gia = [np.log(d.gia[lab == c]).mean() for c in range(k)]
    return d.assign(cluster=np.argsort(np.argsort(gia))[lab]), X


def shapes():
    sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))
    from grid import load

    a = load("main")
    tr, te = a["split"][:2]
    y = a["y"][tr:te].astype(float).reshape(-1, 48, 77)
    day = np.arange(tr, te, 48)
    off = a["holiday"][day].astype(bool)
    wd = a["weekday"][day]
    work, end = (wd < 5) & ~off, (wd >= 5) & ~off
    m = np.nanmean(y[work], 0)
    s = pd.DataFrame(dict(j=np.arange(77), group=a["service"], trust_j=a["trust"]))
    s["night"] = 100 * m[2:10].mean(0) / m.mean(0)  # 01:00 to 05:00
    s["weekend"] = 100 * np.nanmean(y[end], (0, 1)) / m.mean(0)
    return s


def table(year="2025_26"):
    r = pd.read_csv(ROOT / "results/experiments/hospital_forecast_v2/roster.csv").sort_values("j")
    s = shapes().merge(r[["j", "site"]], on="j")
    w = pd.read_parquet(PRIV / "sites.parquet")[
        ["site", "heat_eb", "heat_se", "mild_eb", "cold_eb", "cold_se", "kw"]
    ]
    s = s.merge(w, on="site", how="left", validate="1:1")
    f = pd.read_csv(
        ROOT
        / "results/experiments/clinical_review/profiles/rolling/private/site_forecasts/scores_1440.csv"
    )
    for key in ("large", "temperature"):
        q = (
            f[f.lead_window.eq("week") & f.method.eq(key)]
            .drop_duplicates("site_j")
            .set_index("site_j")
            .crps_pct
        )
        s["crps" if key == "large" else "crps_" + key] = s.j.map(q)
    d, _ = national(year)
    s = s.merge(d[["site", "cluster", "type", "type9", "gia"]], on="site", how="left")
    b, _ = build(year)
    low = lambda c: b["e_" + c] <= b["e_" + c].min() + 1e-9  # noqa: E731
    b["beds"] = np.where(low("single rooms") & low("inpatient meals"), "no", "yes")
    return s.merge(b[["site", "beds"]], on="site", how="left")


def boot(v, a, b, t, draws=3999, seed=0):
    """Difference of means a - b with resampled trusts, and a permutation test of the label among sites."""
    rng = np.random.default_rng(seed)
    u, i = np.unique(t, return_inverse=True)
    w = rng.exponential(size=(draws, len(u)))[:, i]
    f = lambda m: (w[:, m] * v[m]).sum(1) / w[:, m].sum(1)  # noqa: E731
    d = f(a) - f(b)
    pool = np.flatnonzero(a | b)
    r = rankdata(v[pool])
    o = r[np.isin(pool, np.flatnonzero(a))].sum()
    p = np.array([rng.permutation(r)[: a.sum()].sum() for _ in range(draws)])
    m = a.sum() * (len(pool) + 1) / 2
    return (
        v[a].mean() - v[b].mean(),
        *np.quantile(d, (0.025, 0.975)),
        (1 + (abs(p - m) >= abs(o - m)).sum()) / (1 + draws),
    )


def held_out(s, y, cols):
    """Squared error with one trust left out at a time, group means only (or none)."""
    e = np.zeros(len(s))
    for t in s.trust_j.unique():
        te = (s.trust_j == t).to_numpy()
        tr = s[~te]
        mean = tr[y].mean()
        if cols:
            g = tr.groupby(cols)[y].agg(["mean", "size"])
            g = (g["mean"] * g["size"] + mean) / (
                g["size"] + 1
            )  # weight of one site on the overall mean
            key = pd.MultiIndex.from_frame(s.loc[te, cols]) if len(cols) > 1 else s.loc[te, cols[0]]
            p = g.reindex(key).fillna(mean).to_numpy()
        else:
            p = mean
        e[te] = (s.loc[te, y] - p) ** 2
    return e


def links(s, year):
    """Within groups: do variables of the return move with measured demand? Rank correlation, trusts resampled."""
    b, _ = build(year)
    q = s.merge(
        b[["site", "e_mean building year", "o_overheating", "o_elec"]], on="site", how="inner"
    )
    q["reports overheating"] = (q.o_overheating > 0).astype(float).where(q.o_overheating.notna())
    pairs = [
        ("e_mean building year", "heat_eb", (0, 1, 2)), ("e_mean building year", "cold_eb", (0, 1, 2)),
        ("reports overheating", "heat_eb", (0, 1)), ("o_elec", "heat_eb", (0, 1, 2)), ("o_elec", "night", (0, 1, 2)),
        ("e_mean building year", "crps", (0, 1, 2)), ("o_elec", "crps", (0, 1, 2)),
    ]  # fmt: skip
    rng, out = np.random.default_rng(0), []
    for x, y, groups in pairs:
        k = q[q.group.isin(groups) & q[x].notna() & q[y].notna()]

        def corr(k, x=x, y=y):
            r = k.groupby("group")[[x, y]].rank(pct=True)
            return np.corrcoef(r[x], r[y])[0, 1]

        t = {u: v for u, v in k.groupby("trust_j")}
        d = [
            corr(
                pd.concat(
                    [t[u].assign(trust_j=i) for i, u in enumerate(rng.choice(list(t), len(t)))]
                )
            )
            for _ in range(999)
        ]
        lo, hi = np.nanquantile(d, (0.025, 0.975))
        out.append(
            dict(
                year=year,
                outcome=OUTCOMES[y],
                sites=len(k),
                trusts=len(t),
                model=f"rank correlation with {x.split('_')[-1]}",
                change=corr(k),
                lo95=lo,
                hi95=hi,
            )
        )
    # Where the metered sites stand among all sites of their group: mean percentile (50 is typical).
    b["area"] = b.gia
    for c in ("area", "e_mean building year", "o_elec", "o_heat"):
        r = 100 * b.groupby("group")[c].rank(pct=True)
        for g in range(3):
            k = s[["site", "trust_j", "group"]].merge(
                b.assign(r=r)[["site", "r", "group"]], on="site", suffixes=("", "_e")
            )
            k = k[k.group.eq(g) & k.r.notna()]
            t = k.groupby("trust_j").r.agg(["sum", "size"]).to_numpy()
            w = rng.exponential(size=(1999, len(t))) @ t
            lo, hi = np.quantile(w[:, 0] / w[:, 1], (0.025, 0.975))
            out.append(
                dict(
                    year=year,
                    outcome=f"mean national percentile of {c.split('_')[-1]}",
                    sites=len(k),
                    trusts=len(t),
                    model=f"group {g}",
                    change=k.r.mean(),
                    lo95=lo,
                    hi95=hi,
                )
            )
    return out


def main():
    rows = []
    for year in ("2025_26", "2024_25"):
        s = table(year)
        if year == "2025_26":
            s.to_parquet(PRIV / "clusters_metered.parquet")
        rows += links(s, year)
        m = s[s.cluster.notna()].reset_index(drop=True)
        print(year, "in the national solution", len(m), pd.crosstab(m.group, m.cluster).to_dict())
        print(
            s[s.beds.notna()]
            .groupby(["group", "beds"])[[*OUTCOMES, "kw"]]
            .agg(["mean"])
            .round(1)
            .to_string()
        )
        print(s.groupby(["group", "beds"]).size().to_dict())
        for y in OUTCOMES:
            e0, e1, e2, e3 = (
                held_out(m, y, c) for c in ([], ["group"], ["cluster"], ["group", "cluster"])
            )
            w = np.random.default_rng(0).exponential(size=(3999, m.trust_j.nunique()))[
                :, pd.factorize(m.trust_j)[0]
            ]
            for name, e in (("group", e1), ("cluster", e2), ("group and cluster", e3)):
                b = 100 * ((w @ e1) - (w @ e)) / (w @ e0)
                rows.append(
                    dict(
                        year=year,
                        outcome=OUTCOMES[y],
                        sites=len(m),
                        trusts=m.trust_j.nunique(),
                        model=name,
                        explained=100 * (1 - e.sum() / e0.sum()),
                        change=100 * (e1.sum() - e.sum()) / e0.sum(),
                        lo95=np.quantile(b, 0.025),
                        hi95=np.quantile(b, 0.975),
                    )
                )
            q = s[s.beds.notna()].reset_index(drop=True)
            no = (q.group.eq(1) & q.beds.eq("no")).to_numpy()
            for other, b in (
                ("other inpatient with beds", q.group.eq(1) & q.beds.eq("yes")),
                ("other clinical", q.group.eq(2)),
            ):
                d, lo, hi, p = boot(q[y].to_numpy(), no, b.to_numpy(), q.trust_j.to_numpy())
                rows.append(
                    dict(
                        year=year,
                        outcome=OUTCOMES[y],
                        sites=no.sum() + b.sum(),
                        trusts=q.trust_j[no | b].nunique(),
                        model="without beds minus " + other,
                        change=d,
                        lo95=lo,
                        hi95=hi,
                        p=p,
                    )
                )
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "metered.csv", index=False, float_format="%.4g")
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

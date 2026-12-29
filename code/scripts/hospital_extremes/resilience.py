"""Which sites keep their usual demand in extreme heat and cold (resilience of demand), and does this depend on the condition of the buildings?

A site counts as resilient if its forecast demand rises by less than LIMIT % of its mean demand on the hottest 5% of days of summer 2026 and on
the coldest 5% of days of winter 2010-11 (median forecast, all seven lead days; all five weather variables from ERA5, meter readings unchanged).
The meter readings give an independent check: the five hottest and coldest dates of each season against other days of the month.
Intervals: exponential weights on the 18 trusts. Tables hold no single site; site values stay in private/.

    python resilience.py        writes resilience_{classes,relations,buildings}.csv and private/resilience_sites.parquet
"""

import sys

import numpy as np
import pandas as pd
from heterogeneity import outcomes, weights
from readings_only import load
from scenario_base import HOME, PRIVATE, ROOT, four, panel
from scipy.stats import rankdata

LIMIT = 5
CLASSES = ["neither", "heat only", "cold only", "both"]
FOUR = ["Acute, without CHP", "Acute, with CHP", "Other inpatient", "Other clinical"]


def measured():
    """Change on the five hottest and coldest dates of each season against other days of the month, by site (as in readings_only.contrasts)."""
    _, day, use, _, T, y, _, code = load()
    v, m, out = y.mean(1), np.nanmean(T.mean(1), 1), []
    for side, months in (("heat", (6, 7, 8)), ("cold", (12, 1, 2))):
        season, got = day.year + ((day.month == 12) if side == "cold" else 0), []
        for s in np.unique(season[np.isin(day.month, months)]):
            k = np.flatnonzero(use & np.isin(day.month, months) & (season == s))
            if len(k) < 60:
                continue
            pick = k[np.argsort(-m[k] if side == "heat" else m[k])[:5]]
            rest = np.setdiff1d(k, pick)
            for i in pick:
                r = rest[code[rest] == code[i]]
                got.append(
                    np.where(np.isfinite(v[r]).sum(0) >= 2, v[i] - np.nanmean(v[r], 0), np.nan)
                )
        got = np.array(got)
        out.append(np.where(np.isfinite(got).sum(0) >= 8, np.nanmean(got, 0), np.nan))
    return out


def building(sites):
    """Rank (0 to 100) of old and badly kept buildings among NHS sites of the same kind, for the metered sites."""
    sys.path.insert(0, str(ROOT / "code/scripts/estates"))
    from bad_condition import load as eric

    d = eric("2025_26")
    share = lambda v: v.groupby(d.kind).rank(pct=True)  # noqa: E731
    d["rank"] = 100 * share(share(d.condition) + share(-d.mean_build_year))
    return d.set_index("site_code")["rank"].reindex(sites).to_numpy()


def spearman(x, y, trust, w):
    k = np.isfinite(x) & np.isfinite(y)
    x, y, u = rankdata(x[k]), rankdata(y[k]), w[:, trust[k]]
    u = u / u.sum(1, keepdims=True)
    a, b = u @ x, u @ y
    r = (u @ (x * y) - a * b) / np.sqrt((u @ x**2 - a**2) * (u @ y**2 - b**2))
    return r[0], *np.percentile(r[1:], [2.5, 97.5]), int(k.sum())


def split(h, c, limit, keep, trust, w):
    """Share of the sites whose demand rises by at least the limit in heat, in cold, in both or in neither."""
    k = keep & np.isfinite(h) & np.isfinite(c)
    a, b = h[k] >= limit, c[k] >= limit
    v, u = np.column_stack([~a & ~b, a & ~b, ~a & b, a & b]).astype(float), w[:, trust[k]]
    s = 100 * (u @ v) / u.sum(1, keepdims=True)
    return [(s[0, j], *np.percentile(s[1:, j], [2.5, 97.5]), int(k.sum())) for j in range(4)]


def main():
    a = panel()
    out, _ = outcomes(a)
    g, trust = four(a), pd.factorize(a["trust"])[0]
    w, everyone = weights(trust.max() + 1), np.ones(len(trust), bool)
    mh, mc = measured()
    sources = {n: (out[f"heat, {n}"], out[f"cold, {n}"]) for n in ("Large", "six models")} | {
        "readings": (mh, mc)
    }
    sources["Large, heat x 1.7"] = (
        1.7 * out["heat, Large"],
        out["cold, Large"],
    )  # measured against forecast rise in 2025: 10.0 / 5.9
    rows = []
    for name, (h, c) in sources.items():
        for limit in (3, LIMIT, 10):
            for group in ["All sites", *FOUR]:
                keep = everyone if group == "All sites" else g == FOUR.index(group)
                rows += [
                    (name, limit, group, q, *v)
                    for q, v in zip(CLASSES, split(h, c, limit, keep, trust, w), strict=True)
                ]
    t = pd.DataFrame(
        rows, columns=["source", "limit", "group", "class", "share", "lo", "hi", "sites"]
    )
    t.to_csv(HOME / "resilience_classes.csv", index=False)

    b = building(a["site"])
    h, c = sources["Large"]
    pairs = {
        "heat and cold, forecasts": (h, c), "heat and cold, readings": (mh, mc), "heat, forecasts and readings": (h, mh), "cold, forecasts and readings": (c, mc),
        "heat, forecasts and slope of the readings": (h, out["heat, readings"]), "cold, forecasts and slope of the readings": (c, out["cold, readings"]),
        "building and heat, forecasts": (b, h), "building and cold, forecasts": (b, c), "building and heat, readings": (b, mh), "building and cold, readings": (b, mc),
    }  # fmt: skip
    rows = []
    for name, (x, y) in pairs.items():
        for part, keep in (("all", everyone), ("without acute CHP", g != 1)):
            rows.append((name, part, *spearman(np.where(keep, x, np.nan), y, trust, w)))
    r = pd.DataFrame(rows, columns=["pair", "sites_used", "rank_correlation", "lo", "hi", "sites"])
    r.to_csv(HOME / "resilience_relations.csv", index=False)

    bad = b > 200 / 3
    rows = []
    for side, v in (("heat", h), ("cold", c), ("neither", (~(h >= LIMIT) & ~(c >= LIMIT)) * 100.0)):
        for name, keep in (
            ("old and in bad condition", bad),
            ("newer or in better condition", np.isfinite(b) & ~bad),
        ):
            u = w[:, trust[keep]]
            q = (u @ v[keep]) / u.sum(1)
            rows.append((side, name, q[0], *np.percentile(q[1:], [2.5, 97.5]), int(keep.sum())))
    s = pd.DataFrame(rows, columns=["side", "group", "value", "lo", "hi", "sites"])
    s.to_csv(HOME / "resilience_buildings.csv", index=False)
    pd.DataFrame(
        dict(
            site=a["site"],
            group=[FOUR[i] for i in g],
            heat=h,
            cold=c,
            heat_readings=mh,
            cold_readings=mc,
            heat_slope=out["heat, readings"],
            cold_slope=out["cold, readings"],
            building=b,
        )
    ).to_parquet(PRIVATE / "resilience_sites.parquet")
    print(
        t[t.group.eq("All sites")].round(1).to_string(index=False),
        t[t.source.eq("Large") & t.limit.eq(LIMIT)].round(1).to_string(index=False),
        r.round(2).to_string(index=False),
        s.round(1).to_string(index=False),
        sep="\n\n",
    )


if __name__ == "__main__":
    main()

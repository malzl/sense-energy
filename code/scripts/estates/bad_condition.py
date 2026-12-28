"""NHS sites with old buildings and severe backlog: how good is the measure, where are they, and does it matter?

Severe backlog = cost that the trust reports to remove high and significant risks (ERIC). Condition = severe backlog per m2.
Building risk (as in the risk map) = half the rank of the condition, half the rank of the building age; "bad" = highest third.
Comparisons hold the kind of site and its size (thirds of floor area) fixed: total of the bad sites divided by the total expected
from the rate of the other sites in the same stratum. Intervals resample trusts. ERIC is reported by the trusts themselves.

    python bad_condition.py        writes condition_<table>.csv (groups only, no site is named)
"""

import sys

import numpy as np
import pandas as pd
from who_does_well import table, trust_draws

from sense_energy.config import EXTERNAL_DIR, INTERIM_DIR, PROJECT_ROOT

OUT = PROJECT_ROOT / "results/experiments/clinical_review/profiles/scenarios/places"
FILES = {
    "2024_25": ("eric_2024_25/ERIC_-_2024_25_-_Site_data.csv", None),
    "2025_26": ("eric_2025_26/ERIC - 2025_26 - Site data - v2.csv", 1),
}
FIELDS = {
    "clinical incidents, critical risk": "clinical service incidents caused by estates and infrastructure failure related to critical",
    "clinical incidents, other": "clinical service incidents caused by estates and infrastructure failure related to non-critical",
    "estate incidents, critical risk": "estates and facilities related incidents related to critical",
    "overheating": "overheating occurrences triggering a risk assessment",
    "floods": "flood occurrences triggering a risk assessment",
    "lost clinical hours": "most clinically impactful - lost clinical time",
    "unsuitable area": "not functionally suitable - occupied floor area",
    "surveyed": "percentage of gia surveyed",
    "survey year": "formal survey year",
}


def rank(v):
    return 100 * pd.Series(np.asarray(v, float)).rank(pct=True).to_numpy()


def raw(year):
    """The extra ERIC fields of one year by site."""
    name, header = FILES[year]
    for h in [header] if header is not None else [0, 1]:
        d = pd.read_csv(EXTERNAL_DIR / name, encoding="latin1", header=h, low_memory=False)
        low = {str(c).strip().lower(): c for c in d.columns}
        code = next((low[c] for c in low if c.replace("_", " ") == "site code"), None)
        if code is not None:
            break
    out = {"site_code": d[code].astype(str).str.strip()}
    for k, start in FIELDS.items():
        c = next((low[c] for c in low if c.startswith(start)), None)
        if c is not None:
            v = d[c].astype(str).str.replace(",", "").str.strip()
            out[k] = v if k in ("surveyed", "survey year") else pd.to_numeric(v, errors="coerce")
    return pd.DataFrame(out).drop_duplicates("site_code")


def load(year):
    d = table(year).drop_duplicates("site_code").merge(raw(year), on="site_code", how="left")
    d = d[d.mean_build_year.notna() & d.severe.notna()].reset_index(drop=True)
    d["condition"] = d.severe / d.area
    d["risk"] = rank((rank(d.condition) + rank(-d.mean_build_year)) / 2)
    share = lambda v, by: (  # noqa: E731
        100 * pd.Series(np.asarray(v, float)).groupby(by).rank(pct=True).to_numpy()
    )
    d["alike"] = (
        share((share(d.condition, d.kind) + share(-d.mean_build_year, d.kind)) / 2, d.kind)
        > 200 / 3
    )  # within the kind of site
    d["bad"], d["poor"], d["old"] = (
        d.risk > 200 / 3,
        rank(d.condition) > 200 / 3,
        rank(-d.mean_build_year) > 200 / 3,
    )
    d["stratum"] = d.kind.astype(str) + d["size"].astype(str)
    return d


def ratio(d, flag, top, base, W):
    """Total of the flagged sites against the total expected from the other sites of the same kind and size."""
    ok = d[top].notna() & d[base].notna() & (d[base] > 0)
    s = pd.factorize(d.stratum)[0]
    y, x, f = (
        np.where(ok, d[top].fillna(0), 0.0),
        np.where(ok, d[base].fillna(0), 0.0),
        d[flag].to_numpy(bool),
    )
    seen, want = np.zeros(len(W)), np.zeros(len(W))
    for k in np.unique(s):
        a, b = f & (s == k), ~f & (s == k)
        rate = (W[:, b] @ y[b]) / np.maximum(W[:, b] @ x[b], 1e-12)
        seen, want = seen + W[:, a] @ y[a], want + rate * (W[:, a] @ x[a])
    r = seen / np.maximum(want, 1e-12)
    return r[0], *np.percentile(r[1:], [2.5, 97.5]), int((f & ok).sum())


def quality(years):
    """Is the reported backlog a stable measure? Coverage, year of the survey, concentration and agreement between years."""
    rows = []
    for y, d in years.items():
        v = np.sort(d.severe.to_numpy())[::-1]
        rows += [(y, "sites", len(d)), (y, "trusts", d.trust_code.nunique()), (y, "severe backlog, £bn", v.sum() / 1e9), (y, "sites without severe backlog, %", 100 * (v == 0).mean()),
                 (y, "share of severe backlog at the 5% of sites with most, %", 100 * v[: len(v) // 20].sum() / v.sum())]  # fmt: skip
        if "survey year" in d:
            s = pd.to_numeric(d["survey year"].str.extract(r"(20\d\d)")[0], errors="coerce")
            rows += [
                (y, "survey year given, %", 100 * s.notna().mean()),
                (
                    y,
                    "surveyed in 2022 or later, % of these",
                    100 * (s >= 2022).sum() / max(s.notna().sum(), 1),
                ),
            ]
    b = years["2025_26"].set_index("site_code")
    a = (
        pd.read_parquet(INTERIM_DIR / "eric_2023_24_site.parquet")
        .drop_duplicates("site_code")
        .set_index("site_code")
    )
    a = (
        pd.DataFrame(
            dict(condition=(a.backlog_high_risk_gbp + a.backlog_significant_risk_gbp) / a.gia_m2)
        )
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    j = a.join(b.add_suffix("_b"), how="inner")
    j["poor"] = rank(j.condition) > 200 / 3
    rows += [
        ("both", "sites in 2023/24 and 2025/26", len(j)),
        ("both", "rank correlation of the condition", j.condition.corr(j.condition_b, "spearman")),
        ("both", "still in the highest third two years later, %", 100 * j.poor_b[j.poor].mean()),
    ]
    t = pd.get_dummies(b.trust_code, dtype=float).to_numpy()
    z = rank(b.condition)
    n = t.sum(0)
    within = ((z - t @ ((t.T @ z) / n)) ** 2).sum() / (len(z) - len(n))
    rows.append(
        (
            "2025_26",
            "part of the variation of the condition between trusts (adjusted), %",
            100 * (1 - within / z.var(ddof=1)),
        )
    )
    return pd.DataFrame(rows, columns=["year", "what", "value"])


def reporting(d):
    """Do trusts that report backlog also report more incidents? Incidents at sites in good condition, by trust."""
    good, inc = (
        ~d.poor,
        (
            d["clinical incidents, critical risk"].fillna(0)
            + d["clinical incidents, other"].fillna(0)
        )
        > 0,
    )
    t = pd.DataFrame(dict(t=d.trust_code, zero=d.severe == 0, inc=inc, good=good))
    share = t.groupby("t").zero.transform("mean")
    k = good & (d["size"] >= 1)
    rows = [
        (n, int((k & q).sum()), 100 * inc[k & q].mean())
        for n, q in (
            ("trust reports severe backlog at most sites", share <= 0.5),
            ("trust reports none at most sites", share > 0.5),
        )
    ]
    # The comparison inside trusts: the same trust reports both kinds of sites.
    m = pd.DataFrame(dict(t=d.trust_code, s=d.stratum, p=d.poor.astype(float), i=inc.astype(float)))
    for c in ("p", "i"):
        m[c] -= m.groupby(["t"])[c].transform("mean")
    X = pd.get_dummies(m.s, dtype=float)
    X = (X - X.groupby(m.t).transform("mean")).to_numpy()
    r = [v - X @ np.linalg.lstsq(X, v, rcond=None)[0] for v in (m.p.to_numpy(), m.i.to_numpy())]
    W = trust_draws(d.trust_code)
    b = 100 * (W @ (r[0] * r[1])) / (W @ r[0] ** 2)
    rows.append(
        (
            "difference in the share of sites with an incident, highest third against others, inside trusts (points)",
            len(m),
            b[0],
        )
    )
    out = pd.DataFrame(rows, columns=["what", "sites", "value"])
    out["lo"], out["hi"] = np.nan, np.nan
    out.loc[2, ["lo", "hi"]] = np.percentile(b[1:], [2.5, 97.5])
    return out


def where(d, W):
    region = d.commissioning_region.astype(str).str.title().str.replace(" Commissioning Region", "")
    tenure = d.tenure.astype(str)
    sets = {f"kind: {k}": d.kind.eq(k) for k in sorted(d.kind.dropna().unique())} | {
        f"region: {k}": region.eq(k) for k in sorted(region.unique()) if region.eq(k).sum() > 20
    }
    sets |= {
        "PFI": tenure.str.contains("PFI"),
        "leased": tenure.str.contains("ease"),
        "largest third": d["size"].eq(2),
        "smallest third": d["size"].eq(0),
    }
    rows = []
    for k, s in sets.items():
        s = s.to_numpy(float)
        for flag in ("bad", "poor", "old", "alike"):
            r = 100 * (W @ (d[flag].to_numpy(float) * s)) / np.maximum(W @ s, 1e-9)
            rows.append((k, int(s.sum()), flag, r[0], *np.percentile(r[1:], [2.5, 97.5])))
    return pd.DataFrame(rows, columns=["group", "sites", "measure", "share", "lo", "hi"])


def consequences(years):
    rows = []
    for y, d in years.items():
        d, W = d.assign(one=1.0), trust_draws(d.trust_code)
        d["any overheating"], d["any clinical incident"] = (
            (d.overheating > 0).astype(float),
            (d["clinical incidents, critical risk"] > 0).astype(float)
            if "clinical incidents, critical risk" in d
            else np.nan,
        )
        tests = {
            k: (k, "area") for k in FIELDS if k in d and k not in ("surveyed", "survey year")
        } | {
            "electricity": ("elec_all", "area"),
            "heat": ("heat_all", "area"),
            "spending on backlog": ("backlog_spend", "area"),
            "spending per pound of backlog": ("backlog_spend", "backlog"),
        }
        tests |= {
            "sites with overheating": ("any overheating", "one"),
            "sites with a clinical incident": ("any clinical incident", "one"),
        }
        for name, (top, base) in tests.items():
            for flag in ("bad", "poor", "old", "alike"):
                if d[top].notna().sum() > 200:
                    rows.append((y, name, flag, *ratio(d, flag, top, base, W)))
    return pd.DataFrame(rows, columns=["year", "what", "measure", "ratio", "lo", "hi", "sites"])


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_rows", 400)
    years = {y: load(y) for y in FILES}
    now = years["2025_26"]
    for name, t in {
        "quality": quality(years),
        "where": where(now, trust_draws(now.trust_code)),
        "consequences": consequences(years),
        "reporting": reporting(now),
    }.items():
        t.to_csv(OUT / f"condition_{name}.csv", index=False)
        print("\n", name, "\n", t.round(2).to_string())
    sys.exit()

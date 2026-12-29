"""Money in the estates returns (ERIC 2022/23 to 2025/26): energy bills, backlog, investment, and the gap to comparable sites.

ERIC has no field called "opportunity". This script derives one: energy cost above the level of comparable sites (same type and
size), at the price that each site pays. The gap also contains activity, equipment and reporting errors, so it is an upper limit
for savings, not a forecast. Clinical sites in England; intervals from trusts (exponential weights).

    python eric_money.py        writes results/experiments/estates/money/*.csv (aggregates only)
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_weather_profiles"))
from national import TYPES  # noqa: E402

EXT, OUT = ROOT / "code/data/external", ROOT / "results/experiments/estates/money"
SITE = {
    "2022_23": ("eric_2022_23/site.csv", 0),
    "2023_24": ("eric/energy_systems_catapult.estates_returns_information_collection_eric_2023_24.eric_2023_24_site_data.csv", 0),
    "2024_25": ("eric_2024_25/ERIC_-_2024_25_-_Site_data.csv", 0),
    "2025_26": ("eric_2025_26/ERIC - 2025_26 - Site data - v2.csv", 1),
}  # fmt: skip
TRUST = {
    "2023_24": ("eric/energy_systems_catapult.estates_returns_information_collection_eric_2023_24.eric_2023_24_trust_data.csv", 0),
    "2024_25": ("eric_2024_25/ERIC_-_2024_25_-_Trust_data.csv", 0),
    "2025_26": ("eric_2025_26/ERIC - 2025_26 - Trust data.csv", 1),
}  # fmt: skip
GOOD = {"elec": (5, 60), "gas": (2, 20)}  # plausible prices, pence per kWh
DRAWS = 999


def read(path, header):
    d = pd.read_csv(EXT / path, encoding="latin-1", dtype=str, header=header, low_memory=False)
    d.columns = [re.sub(r"\s*\([^)]*\)\s*$", "", c).strip().lower() for c in d.columns]
    return d.loc[:, ~d.columns.duplicated()]


def number(d, name):
    v = d[name] if name in d else pd.Series(np.nan, d.index)
    return pd.to_numeric(v.astype(str).str.replace(",", ""), errors="coerce")


def site(y):
    d = read(*SITE[y])
    out = pd.DataFrame(
        {k: d[k.replace("_", " ")] for k in ("site_code", "trust_code", "site_type")}
    )
    out["tenure"] = d.get("tenure", "")
    out["area"] = number(d, "gross internal floor area")
    # The names of the cost and the use columns differ for the green tariff, so each set is read by its own ending.
    power = [c for c in d if c.startswith("electricity - ")]
    out["elec_gbp"] = sum(number(d, c).fillna(0) for c in power if c.endswith(" costs"))
    out["elec_kwh"] = sum(number(d, c).fillna(0) for c in power if c.endswith(" consumed"))
    out["gas_gbp"], out["gas_kwh"] = (
        number(d, "gas costs").fillna(0),
        number(d, "gas consumed").fillna(0),
    )
    rest = [
        "oil costs",
        "non-fossil fuel - renewable costs",
        "other energy costs",
        "electricity purchased from chp costs",
        "thermal energy purchased from chp costs",
        "steam costs",
        "hot water costs",
    ]
    out["other_gbp"] = sum(number(d, k).fillna(0) for k in rest)
    out["water_gbp"] = number(d, "water and sewerage cost").fillna(0)
    for k in ("high", "significant", "moderate", "low"):
        out[f"backlog_{k}"] = number(d, f"cost to eradicate {k} risk backlog").fillna(0)
    out["backlog_spend"] = sum(
        number(d, c).fillna(0) for c in d if c.startswith("investment to reduce backlog")
    )
    out["led"] = number(d, "led lighting coverage")
    out["chp"] = number(d, next((c for c in d if "chp units operated" in c), "")).fillna(0) > 0
    out["kind"] = out.site_type.map(TYPES)
    return out


def totals(all_years):
    rows = []
    for y, d in all_years.items():
        b = d.filter(like="backlog_").drop(columns="backlog_spend").sum()
        ok = {k: d[f"{k}_kwh"].gt(1000) & d[f"{k}_gbp"].gt(0) for k in GOOD}
        price = {
            k: 100 * d.loc[ok[k], f"{k}_gbp"].sum() / d.loc[ok[k], f"{k}_kwh"].sum() for k in GOOD
        }
        rows.append(dict(year=y, sites=len(d), elec_m=d.elec_gbp.sum() / 1e6, gas_m=d.gas_gbp.sum() / 1e6, other_energy_m=d.other_gbp.sum() / 1e6, water_m=d.water_gbp.sum() / 1e6,
                         elec_twh=d.elec_kwh.sum() / 1e9, gas_twh=d.gas_kwh.sum() / 1e9, elec_p=price["elec"], gas_p=price["gas"], backlog_bn=b.sum() / 1e9,
                         backlog_high_significant_bn=(b["backlog_high"] + b["backlog_significant"]) / 1e9, backlog_spend_bn=d.backlog_spend.sum() / 1e9))  # fmt: skip
    return pd.DataFrame(rows)


def clinical(d, fuel):
    """Sites with a plausible price and use per floor area; CHP sites are left out because gas makes their electricity."""
    d = d[
        d.kind.notna() & (d.area > 0) & ~d.chp & (d[f"{fuel}_kwh"] > 0) & (d[f"{fuel}_gbp"] > 0)
    ].copy()
    d["price"], d["use"] = 100 * d[f"{fuel}_gbp"] / d[f"{fuel}_kwh"], d[f"{fuel}_kwh"] / d.area
    lo, hi = (10, 500) if fuel == "elec" else (10, 800)
    return d[d.price.between(*GOOD[fuel]) & d.use.between(lo, hi)].reset_index(drop=True)


def residual(d, w):
    """Log use per floor area against sites of the same type and size."""
    lg = np.log(d.area.to_numpy())
    X = np.c_[pd.get_dummies(d.kind).to_numpy(float), lg - lg.mean(), (lg - lg.mean()) ** 2]
    y = np.log(d.use.to_numpy())
    A = (X * w[:, None]).T
    return y - X @ np.linalg.lstsq(A @ X, A @ y, rcond=None)[0]


def quantile(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return x[o][np.searchsorted(c, q * c[-1])]


def gap(d, fuel, seed=20261228):
    """Cost above the median and above the best quarter of comparable sites, and cost of a price above the median."""
    code, names = pd.factorize(d.trust_code)
    W = np.r_[
        [np.ones(len(d))],
        np.random.default_rng(seed).exponential(size=(DRAWS, len(names)))[:, code],
    ]
    cost = d[f"{fuel}_gbp"].to_numpy()
    kinds = d.kind.to_numpy()
    groups = {"all": np.ones(len(d), bool)} | {k: kinds == k for k in np.unique(kinds)}
    out = {}
    for w in W:
        r = residual(d, w)
        mid, best = (
            sum(
                np.where(kinds == k, quantile(r[kinds == k], w[kinds == k], q), 0)
                for k in np.unique(kinds)
            )
            for q in (0.5, 0.25)
        )
        p = d.price.to_numpy()
        pm = quantile(p, w, 0.5)
        for name, saved in (
            ("use above median", 1 - np.exp(np.minimum(0, mid - r))),
            ("use above best quarter", 1 - np.exp(np.minimum(0, best - r))),
            ("price above median", 1 - np.minimum(1, pm / p)),
        ):
            for g, s in groups.items():
                out.setdefault((name, g), []).append(
                    100 * np.sum(w[s] * cost[s] * saved[s]) / np.sum(w[s] * cost[s])
                )
    return pd.DataFrame(
        [
            dict(
                fuel=fuel,
                measure=m,
                group=g,
                sites=int(groups[g].sum()),
                cost_m=cost[groups[g]].sum() / 1e6,
                share=v[0],
                lo=np.percentile(v[1:], 2.5),
                hi=np.percentile(v[1:], 97.5),
                gbp_m=v[0] * cost[groups[g]].sum() / 1e8,
            )
            for (m, g), v in out.items()
        ]
    )


def lasting(all_years, fuel):
    """Does a gap last? Gap of 2025/26 explained by the gap of an earlier year (1 = all of it stays, 0 = chance)."""
    now = clinical(all_years["2025_26"], fuel)
    now["r"] = residual(now, np.ones(len(now)))
    rows = []
    for y in ("2022_23", "2023_24", "2024_25"):
        b = clinical(all_years[y], fuel)
        b["r"] = residual(b, np.ones(len(b)))
        m = now[["site_code", "trust_code", "r"]].merge(
            b[["site_code", "r"]], on="site_code", suffixes=("", "_before")
        )
        top = m.r_before > m.r_before.quantile(0.75)
        rows.append(
            dict(
                fuel=fuel,
                before=y,
                sites=len(m),
                slope=np.polyfit(m.r_before, m.r, 1)[0],
                correlation=m.r.corr(m.r_before, method="spearman"),
                excess_before=100 * (np.exp(m.r_before[top].median()) - 1),
                excess_now=100 * (np.exp(m.r[top].median()) - 1),
            )
        )
    return pd.DataFrame(rows)


def schemes():
    rows = []
    for y, f in TRUST.items():
        d = read(*f)
        n, c, t = (
            number(d, k)
            for k in (
                "number of energy efficient schemes",
                "energy efficient schemes costs",
                "carbon savings from investment in energy efficient schemes",
            )
        )
        both = (c > 0) & (t > 0)
        rate = (c / t)[both]
        rows.append(dict(year=y, trusts=len(d), trusts_with_schemes=int((n > 0).sum()), schemes=n.sum(), cost_m=c.sum() / 1e6, tonnes=t.sum(), trusts_with_both=int(both.sum()), cost_both_m=c[both].sum() / 1e6, tonnes_both=t[both].sum(),
                         gbp_per_tonne_total=c[both].sum() / t[both].sum(), gbp_per_tonne_median=rate.median(), q25=rate.quantile(0.25), q75=rate.quantile(0.75)))  # fmt: skip
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    y = {k: site(k) for k in SITE}
    pd.set_option("display.width", 250, "display.max_columns", 40)
    tables = {"totals": totals(y), "schemes": schemes()}
    tables["gaps"] = pd.concat([gap(clinical(y["2025_26"], f), f) for f in GOOD])
    tables["lasting"] = pd.concat([lasting(y, f) for f in GOOD])
    for k, t in tables.items():
        t.to_csv(OUT / f"{k}.csv", index=False)
        print(f"\n{k}\n{t.round(2).to_string(index=False)}")
    d = y["2025_26"]
    print(
        "\nby tenure\n",
        d.groupby("tenure")[["elec_gbp", "gas_gbp"]].agg(["count", "sum"]).round(-3).to_string(),
    )


if __name__ == "__main__":
    main()

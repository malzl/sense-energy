"""Checks of the two links found in intervention_effects.py, and room for new equipment (exploratory, after the first results).

python intervention_checks.py links      building condition and free grid capacity; energy use and overheating -> interventions/links.csv
python intervention_checks.py room       how much more peak demand the connections allow                       -> interventions/room.csv
"""

import sys

import numpy as np
import pandas as pd
from intervention_effects import OUT, YEARS, fit, table


def capacity_table():
    d = table()
    d["used"] = 100 * d.max_kw / (0.95 * d.kva)
    ratio = d.max_kw / (d.elec_kwh / 8760)
    d["plausible"] = ratio.between(1, 8) & d.used.between(2, 150) & (d.kva > 20)
    d["strict"] = ratio.between(1.2, 5) & d.used.between(10, 110) & (d.kva > 50)
    d["severe_rank"] = 10 * d.assign(v=(d.backlog_high + d.backlog_significant) / d.area).groupby(
        ["year", "kind"]
    ).v.rank(pct=True)
    d["age_rank"] = 10 * (-d.built).groupby([d.year, d.kind]).rank(pct=True)
    d["bad"] = d.building / 10  # rank of age and severe backlog, 0 to 10
    d["log_area"] = np.log(d.area)
    d["elec"] = np.log2((d.elec_kwh / d.area).where((d.elec_kwh / d.area).between(10, 500)))
    d["log_kw"], d["log_kva"] = (
        100 * np.log(d.max_kw.where(d.max_kw > 0) / d.area),
        100 * np.log(d.kva.where(d.kva > 0) / d.area),
    )
    return d


def row(rows, label, d, y, xs, cell):
    b, n, t = fit(d, y, xs, cell)
    rows.append(
        (
            label,
            y,
            xs[0],
            b[0, 0],
            *np.percentile(b[1:, 0], [2.5, 97.5]),
            b[0, 0] / b[1:, 0].std(),
            n,
            t,
        )
    )


def links():
    d, rows = capacity_table(), []
    p = d[d.plausible]
    st = lambda v: v.stratum + v.year  # noqa: E731
    row(rows, "main", p, "used", ["bad"], st(p))
    row(rows, "exact floor area", p, "used", ["bad", "log_area"], st(p))
    row(rows, "exact floor area and energy use", p, "used", ["bad", "log_area", "elec"], st(p))
    row(rows, "within trusts", p, "used", ["bad", "log_area"], p.trust_code + p.kind + p.year)
    v = d[d.strict]
    row(rows, "stricter check of the values", v, "used", ["bad"], st(v))
    v = p[~p.chp]
    row(rows, "without CHP", v, "used", ["bad"], st(v))
    v = p[p.max_kw != p.kva]
    row(rows, "maximum and capacity not equal", v, "used", ["bad"], st(v))
    for y in YEARS:
        v = p[p.year.eq(y)]
        row(rows, y, v, "used", ["bad"], v.stratum)
    for k in ("acute", "community", "mental health", "non-inpatient"):
        v = p[p.kind.eq(k)]
        row(rows, k, v, "used", ["bad"], st(v))
    row(rows, "severe backlog only", p, "used", ["severe_rank"], st(p))
    row(rows, "age only", p, "used", ["age_rank"], st(p))
    row(rows, "maximum demand per m2 (log points)", p, "log_kw", ["bad", "log_area"], st(p))
    row(rows, "capacity per m2 (log points)", p, "log_kva", ["bad", "log_area"], st(p))
    q = d[d.overheating.notna()].copy()
    q["overheating_report"], q["flood_report"] = 100.0 * (q.overheating > 0), 100.0 * (q.flood > 0)
    q["incident_report"] = (100.0 * (q.incidents > 0)).where(q.incidents.notna())
    q["heat_use"] = np.log2(
        (q.heat_kwh / q.area).where((q.heat_kwh / q.area).between(10, 800) & ~q.chp)
    )
    q["hot"] = q.hot_city / 5
    cell = q.trust_code + q.year + q.kind
    for y in ("overheating_report", "flood_report", "incident_report"):
        row(
            rows,
            "within trusts, exact floor area, hot days",
            q,
            y,
            ["elec", "log_area", "hot"],
            cell,
        )
        row(rows, "same, heating", q, y, ["heat_use", "log_area", "hot"], cell)
    q["water_use"] = np.log2((q.water / q.area).where((q.water / q.area).between(0.05, 10)))
    row(
        rows,
        "same, with water use (activity)",
        q,
        "overheating_report",
        ["elec", "water_use", "log_area", "hot"],
        cell,
    )
    t = pd.DataFrame(
        rows,
        columns=["design", "outcome", "trait", "slope", "lo", "hi", "z", "site_years", "trusts"],
    )
    t.to_csv(OUT / "links.csv", index=False)
    print(t.round(2).to_string())


def room():
    """Share of the connections that would be too small if the highest demand rises by a given amount."""
    d = capacity_table()
    d = (
        d[d.plausible & d.year.isin(YEARS[-2:])]
        .sort_values("year")
        .drop_duplicates("site_code", keep="last")
    )
    d = d[d.building.notna() & d.hot_city.notna()]
    third = lambda v: v.rank(pct=True) > 2 / 3  # noqa: E731
    d["old_bad"], d["hot3"], d["people3"] = (
        d.building > 200 / 3,
        d.hot_city > d.hot_city.quantile(2 / 3),
        third(d.people),
    )
    trust, names = pd.factorize(d.trust_code)
    w = np.random.default_rng(5).exponential(size=(2001, len(names)))
    w[0] = 1
    u = w[:, trust]
    rows = []
    groups = {
        "all": np.ones(len(d), bool),
        "acute": d.kind.eq("acute"),
        "old and in bad condition": d.old_bad,
        "newer or in better condition": ~d.old_bad,
        "hot": d.hot3,
        "hot, old and in bad condition": d.old_bad & d.hot3,
        "many vulnerable people": d.people3,
    }
    for g, m in groups.items():
        m = np.asarray(m)
        for x in (0, 10, 20, 30, 50):
            over = (d.used.to_numpy() * (1 + x / 100) > 100).astype(float)
            q = 100 * (u[:, m] @ over[m]) / u[:, m].sum(1)
            rows.append((g, x, q[0], *np.percentile(q[1:], [2.5, 97.5]), m.sum()))
    t = pd.DataFrame(rows, columns=["group", "more_peak", "too_small", "lo", "hi", "sites"])
    t.to_csv(OUT / "room.csv", index=False)
    print(t.pivot(index="group", columns="more_peak", values="too_small").round(1).to_string())
    print(
        t[t.group.isin(["old and in bad condition", "newer or in better condition"])]
        .round(1)
        .to_string()
    )
    print("median use", d.groupby("old_bad").used.median().round(1).to_dict(), len(d))
    # Same kind and size.
    b, n, k = fit(
        d.assign(
            old_bad=d.old_bad.astype(float),
            over80=100.0 * (d.used > 80),
            over100=100.0 * (d.used > 100),
        ),
        "over80",
        ["old_bad"],
        d.stratum,
    )
    print(
        "over 80 %, same kind and size",
        b[0, 0].round(1),
        np.percentile(b[1:, 0], [2.5, 97.5]).round(1),
    )


if __name__ == "__main__":
    {"links": links, "room": room}[sys.argv[1]]()

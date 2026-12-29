"""Which properties of a site do models use to predict energy use, overheating and free grid capacity? SHAP for sites in England (ERIC 2022/23 to 2025/26).

Protocol: scenarios/INTERVENTIONS.md, part E. Every site is predicted by a LightGBM model that has not seen its trust (ten groups of trusts).
SHAP values come from the same left-out predictions. "gain" compares the model with one that knows only the kind of site, the floor area and the year.
SHAP explains the model. It is not the effect of an intervention (part E2 compares both for LED lights).

    python shap_sites.py            writes shap/sites_skill.csv, shap/sites.csv, shap/led.csv
"""

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from intervention_checks import capacity_table
from intervention_effects import HOME, YEARS
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

OUT = HOME / "shap"
BASIC = ["kind of site", "floor area", "year"]
FULL = [*BASIC, "building age", "severe backlog", "other backlog", "spending on backlog", "LED share", "heat pumps", "CHP units", "trust-owned solar", "heated volume per area",
        "medical equipment cost", "leased", "PFI or LIFT", "hot days", "warm nights", "population density", "deprivation nearby", "people aged 75 or over nearby"]  # fmt: skip
USE = ["electricity per area", "heating per area", "water per area"]


def data():
    d = capacity_table()
    per = lambda k: d[k] / d.area  # noqa: E731
    ok = lambda v, lo, hi: v.where(v.between(lo, hi))  # noqa: E731
    f = pd.DataFrame(index=d.index)
    f["kind of site"] = pd.factorize(d.kind, sort=True)[0]
    f["floor area"], f["year"] = np.log(d.area), d.year.map({y: i for i, y in enumerate(YEARS)})
    f["building age"], f["severe backlog"] = (
        2025 - d.built,
        (d.backlog_high + d.backlog_significant) / d.area,
    )
    f["other backlog"], f["spending on backlog"] = (
        (d.backlog_moderate + d.backlog_low) / d.area,
        per("backlog_spend"),
    )
    f["LED share"], f["heat pumps"], f["CHP units"] = (
        ok(d.led, 0, 100),
        (d.heat_pumps > 0).astype(float),
        d.chp.astype(float),
    )
    f["trust-owned solar"], f["heated volume per area"] = (
        per("solar").fillna(0),
        ok(per("volume"), 1, 8),
    )
    f["medical equipment cost"] = per("equipment")
    t = d.tenure.astype(str)
    f["leased"], f["PFI or LIFT"] = (
        t.str.contains("ease").astype(float),
        t.str.contains("PFI|LIFT").astype(float),
    )
    f["hot days"], f["warm nights"], f["population density"] = (
        d.hot_city,
        d.night_city,
        np.log1p(d.density_5km),
    )
    f["deprivation nearby"], f["people aged 75 or over nearby"] = d.imd_5km, d.age75_5km
    f["electricity per area"], f["heating per area"] = (
        np.log(ok(per("elec_kwh"), 10, 500)),
        np.log(ok(per("heat_kwh"), 10, 800).where(~d.chp)),
    )
    f["water per area"] = np.log(ok(per("water"), 0.05, 10))
    y = {
        "electricity per area": (100 * f["electricity per area"].where(~d.chp), "regression", FULL),
        "heating per area": (100 * f["heating per area"], "regression", FULL),
        "overheating reported": (
            (d.overheating > 0).astype(float).where(d.overheating.notna()),
            "binary",
            FULL + USE,
        ),
        "share of the grid connection used": (d.used.where(d.plausible), "regression", FULL + USE),
    }
    return d, f, y


def learn(x, y, goal, seed):
    p = dict(
        objective=goal,
        num_leaves=15,
        min_data_in_leaf=40,
        learning_rate=0.04,
        feature_fraction=0.7,
        bagging_fraction=0.8,
        bagging_freq=1,
        verbosity=-1,
        num_threads=1,
        seed=seed,
    )
    return lgb.train(p, lgb.Dataset(x, y), 250)


def left_out(x, y, goal, trust, seed):
    """Predictions and SHAP values for trusts that the model has not seen."""
    names = np.unique(trust)
    fold = dict(zip(names, np.random.default_rng(seed).permutation(len(names)) % 10, strict=True))
    k = np.array([fold[t] for t in trust])
    p, c = np.empty(len(y)), np.empty(x.shape)
    for i in range(10):
        m = learn(x[k != i], y[k != i], goal, seed)
        p[k == i] = m.predict(x[k == i], raw_score=True)
        c[k == i] = m.predict(x[k == i], pred_contrib=True)[:, :-1]
    return p, c


def skill(goal, y, p, w):
    if goal == "binary":
        return roc_auc_score(y, p, sample_weight=w)
    return 1 - np.average((y - p) ** 2, weights=w) / np.average(
        (y - np.average(y, weights=w)) ** 2, weights=w
    )


def one(name, f, y, goal, cols, trust, seed):
    full = left_out(f[cols].to_numpy(float), y, goal, trust, seed)
    basic = left_out(f[BASIC].to_numpy(float), y, goal, trust, seed)[0]
    return name, seed, *full, basic


def main():
    d, f, targets = data()
    jobs, kept = [], {}
    for name, (y, goal, cols) in targets.items():
        k = np.isfinite(y.to_numpy(float))
        kept[name] = k
        jobs += [
            (name, f[k], y[k].to_numpy(float), goal, cols, d.trust_code[k].to_numpy(), s)
            for s in range(3)
        ]
    got = Parallel(n_jobs=4)(delayed(one)(*j) for j in jobs)
    rows, table, led = [], [], []
    for name, (y, goal, cols) in targets.items():
        r = [g for g in got if g[0] == name]
        k = kept[name]
        yy, p, c, b = (
            y[k].to_numpy(float),
            np.mean([g[2] for g in r], 0),
            np.mean([g[3] for g in r], 0),
            np.mean([g[4] for g in r], 0),
        )
        trust, names = pd.factorize(d.trust_code[k])
        w = np.random.default_rng(9).exponential(size=(400, len(names)))
        w[0] = 1
        s = np.array([[skill(goal, yy, p, u[trust]), skill(goal, yy, b, u[trust])] for u in w])
        gain = s[:, 0] - s[:, 1]
        rows.append(
            (
                name,
                "AUC" if goal == "binary" else "R2",
                *s[0],
                gain[0],
                *np.percentile(gain[1:], [2.5, 97.5]),
                len(yy),
                len(names),
            )
        )
        x = f.loc[k, cols]
        for q, col in enumerate(cols):
            v = x[col].to_numpy(float)
            fin = np.isfinite(v)
            top = (
                fin & (v >= np.nanquantile(v, 0.8))
                if len(np.unique(v[fin])) > 5
                else v == np.nanmax(v)
            )
            low = (
                fin & (v <= np.nanquantile(v, 0.2))
                if len(np.unique(v[fin])) > 5
                else v == np.nanmin(v)
            )
            m = (w[:, trust] @ np.abs(c[:, q])) / w[:, trust].sum(1)
            table.append(
                (
                    name,
                    col,
                    m[0],
                    *np.percentile(m[1:], [2.5, 97.5]),
                    c[top, q].mean() - c[low, q].mean(),
                )
            )
        if name == "electricity per area":
            v = x["LED share"].to_numpy(float)
            q = cols.index("LED share")
            fin = np.isfinite(v)
            u = w[:, trust[fin]]
            xx, cc = v[fin] / 10, c[fin, q]
            mx = (u @ xx) / u.sum(1)
            slope = ((u * cc) @ xx - (u @ cc) * mx) / ((u @ xx**2) - u.sum(1) * mx**2)
            led.append(("SHAP, all sites", slope[0], *np.percentile(slope[1:], [2.5, 97.5])))
    pd.DataFrame(
        rows,
        columns=[
            "target",
            "measure",
            "skill",
            "skill_basic",
            "gain",
            "lo",
            "hi",
            "site_years",
            "trusts",
        ],
    ).to_csv(OUT / "sites_skill.csv", index=False)
    t = pd.DataFrame(
        table, columns=["target", "property", "mean_abs", "lo", "hi", "high_minus_low"]
    )
    t.to_csv(OUT / "sites.csv", index=False)
    e = pd.read_csv(HOME / "interventions/equipment.csv").query(
        "outcome == 'electricity' and cause == 'led'"
    )
    for g in ("one year", "three years"):
        r = e[e.design.eq(g)].iloc[0]
        led.append((f"sites that installed LED lights, {g}", r.effect, r.lo, r.hi))
    pd.DataFrame(led, columns=["method", "percent_per_ten_points", "lo", "hi"]).to_csv(
        OUT / "led.csv", index=False
    )
    print(pd.read_csv(OUT / "sites_skill.csv").round(3).to_string())
    for name in targets:
        print(
            name,
            "\n",
            t[t.target.eq(name)]
            .sort_values("mean_abs", ascending=False)
            .head(9)
            .round(3)
            .to_string(),
        )
    print(pd.read_csv(OUT / "led.csv").round(2).to_string())


if __name__ == "__main__":
    sys.exit(main())

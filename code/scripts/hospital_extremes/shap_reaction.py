"""SHAP for the differences between the 77 sites in their reaction to heat and cold (readings). One question first: can a model predict the reaction of a
site whose trust it has not seen? If not, the SHAP values describe noise and are reported only for completeness.

    python shap_reaction.py       -> shap/reaction.csv, shap/reaction_skill.csv; also interventions/season_room.csv (summer against winter peak)
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from heterogeneity import traits
from scenario_base import HOME, four, panel


def highest(y):
    """99.9% quantile of the half-hours by site; missing if more than 10% of the readings are missing."""
    return np.where(np.isfinite(y).mean(0) > 0.9, np.nanpercentile(y, 99.9, axis=0), np.nan)


def main():
    a = panel()
    out, f, g, chp = traits(a)
    trust = pd.factorize(a["trust"])[0]
    names, x = list(f), np.column_stack(list(f.values())).astype(float)
    rows, skill = [], []
    for o in ("heat, readings", "cold, readings"):
        y = out[o] if o.startswith("heat") else -out[o] if np.nanmean(out[o]) < 0 else out[o]
        k = np.isfinite(y) & (four(a) != 1)
        X, Y, T = x[k], pd.Series(y[k]).rank(pct=True).to_numpy(), trust[k]
        P, C = np.zeros((10, k.sum())), np.zeros((10, *X.shape))
        for seed in range(10):
            for t in np.unique(T):
                m = t == T
                q = dict(
                    objective="regression",
                    num_leaves=4,
                    min_data_in_leaf=8,
                    learning_rate=0.05,
                    feature_fraction=0.5,
                    bagging_fraction=0.8,
                    bagging_freq=1,
                    verbosity=-1,
                    num_threads=1,
                    seed=seed,
                )
                fit = lgb.train(q, lgb.Dataset(X[~m], Y[~m]), 80)
                P[seed, m], C[seed][m] = (
                    fit.predict(X[m]),
                    fit.predict(X[m], pred_contrib=True)[:, :-1],
                )
        p, c = P.mean(0), C.mean(0)
        mean = np.array([Y[t != T].mean() for t in T])
        w = np.random.default_rng(2).exponential(size=(2000, T.max() + 1))[:, T]
        w[0] = 1
        r = 1 - (w @ (Y - p) ** 2) / (w @ (Y - mean) ** 2)
        skill.append((o, r[0], *np.percentile(r[1:], [2.5, 97.5]), k.sum()))
        for j, n in enumerate(names):
            v = np.abs(c[:, j]) * 100
            m = (w @ v) / w.sum(1)
            rows.append((o, n, m[0], *np.percentile(m[1:], [2.5, 97.5])))
    pd.DataFrame(skill, columns=["target", "skill", "lo", "hi", "sites"]).to_csv(
        HOME / "shap/reaction_skill.csv", index=False
    )
    t = pd.DataFrame(rows, columns=["target", "property", "mean_abs_rank_points", "lo", "hi"])
    t.to_csv(HOME / "shap/reaction.csv", index=False)
    print(pd.DataFrame(skill).round(3).to_string())
    print(
        t.sort_values(["target", "mean_abs_rank_points"], ascending=False)
        .groupby("target")
        .head(5)
        .round(2)
        .to_string()
    )
    # Highest half-hour of a summer against the highest half-hour of the winter that follows, 2023 to 2025.
    d, g4 = pd.DatetimeIndex(a["wall"]), four(a)
    y, res = 100 * a["y"] / a["scale"], []
    for year in (2023, 2024, 2025):
        s = (d.year == year) & np.isin(d.month, (6, 7, 8))
        v = (d >= f"{year}-11-01") & (d < f"{year + 1}-03-01")
        res.append(100 * (highest(y[v]) / highest(y[s]) - 1))
    r = np.stack(res)
    rows = []
    for n, m in (
        ("all without acute CHP", g4 != 1),
        ("acute without CHP", g4 == 0),
        ("other inpatient", g4 == 2),
        ("other clinical", g4 == 3),
    ):
        v = r[:, m]
        rows.append(
            (
                n,
                np.nanmedian(v),
                *np.nanpercentile(v, [25, 75]),
                100 * np.nanmean(v < 0),
                int(np.isfinite(v).any(0).sum()),
            )
        )
    t = pd.DataFrame(rows, columns=["group", "median_room", "q25", "q75", "summer_higher", "sites"])
    t.to_csv(HOME / "interventions/season_room.csv", index=False)
    print("winter peak above summer peak, %\n", t.round(1).to_string())


if __name__ == "__main__":
    main()

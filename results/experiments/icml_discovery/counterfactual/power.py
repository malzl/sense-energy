"""Signal size, site heterogeneity and falsification on the masked SENSE panel.

This script imports the same frozen forecasts as masked.py. No site statistics
are exported. The intervals condition on the data and thresholds used to fit.
"""

import numpy as np
import pandas as pd
from masked import HERE, forecast, load

METHODS = ["night ridge", "weather trees", "night trees", "weekday shift"]
DOSES = [0, 0.5, 1, 2, 4, 8]


def slopes(x, y, weeks):
    def slope(a, b):
        dx = a - a.mean()
        return (dx @ b) / (dx @ dx)

    score = slope(x, y)
    leave_out = np.stack([slope(x[weeks != j], y[weeks != j]) for j in np.unique(weeks)])
    se = leave_out.std(axis=0) * np.sqrt(len(leave_out) - 1)
    return score, score / np.maximum(se, 1e-8)


def panel(df):
    rows = []
    for (_, _, yr), d in df[~df.listed].groupby(["i", "trust", "year"]):
        weeks = ((d.date - pd.Timestamp(yr, 3, 1)).dt.days // 7).to_numpy()
        sunshine = d.sun.to_numpy()
        errors = -d[METHODS].to_numpy()
        raw = np.minimum(d.actual.to_numpy()[:, None], sunshine[:, None] * np.array(DOSES))
        y = (errors[:, :, None] + raw[:, None, :]).reshape(len(d), -1)
        # An exposure shifted by seven days (no change to the injections).
        # Exclude days missing the future observation, in both comparison groups.
        future = (
            d.set_index("date")
            .sun.reindex(d.date.to_numpy(dtype="datetime64[ns]") + np.timedelta64(7, "D"))
            .to_numpy()
        )
        for test in ["actual", "seven days later"]:
            keep = np.isfinite(future) if test != "actual" else np.ones(len(d), dtype=bool)
            x = future if test != "actual" else sunshine
            for kind, b in zip(
                ["raw", "week jackknife"], slopes(x[keep], y[keep], weeks[keep]), strict=True
            ):
                for method, coeff in zip(METHODS, b.reshape(len(METHODS), -1), strict=True):
                    rows.append(
                        dict(
                            year=yr,
                            trust=d.trust.iloc[0],
                            stable=d.no_solar.iloc[0],
                            method=method,
                            score=kind,
                            exposure=test,
                            **{str(s): v for s, v in zip(DOSES, coeff, strict=True)},
                        )
                    )
    return pd.DataFrame(rows)


def summarise(raw):
    rows = []
    for cohort, u in [("all", raw), ("stable zero solar", raw[raw.stable])]:
        for (model, score, exposure), g in u.groupby(["method", "score", "exposure"]):
            train = g[g.year == 2024]
            test = g[g.year == 2026]
            t, labels = pd.factorize(test.trust)
            cut = np.array(
                [
                    np.quantile(train.loc[train.trust != k, "0"], 0.95, method="higher")
                    for k in labels
                ]
            )[t]
            across = (t[:, None] != t[None, :]).astype(float)
            rng = np.random.default_rng(7441)
            wt = np.vstack([np.ones(len(labels)), rng.exponential(size=(3999, len(labels)))])
            wt /= wt.sum(1, keepdims=True)
            z = np.eye(len(labels))[t]

            def pairs(x, test=test, across=across, wt=wt, z=z):
                # If both trajectories have zero estimated change, give half credit.
                ref = test["0"].to_numpy()
                kernel = ((x[:, None] > ref) + 0.5 * (x[:, None] == ref)) * across
                return np.sum((wt @ (z.T @ kernel @ z)) * wt, axis=1) / np.sum(
                    (wt @ (z.T @ across @ z)) * wt, axis=1
                )

            def stats(label, x):
                lo, hi = np.quantile(x[1:], [0.025, 0.975])
                return {label: x[0], label + "_lo": lo, label + "_hi": hi}

            null = (test["0"].to_numpy() > cut).astype(float)
            weights = wt[:, t]
            weights /= weights.sum(1, keepdims=True)
            for dose in DOSES:
                arr = test[str(dose)].to_numpy()
                flag = (arr > cut).astype(float)
                rows.append(
                    dict(
                        group=cohort,
                        model=model,
                        score=score,
                        solar=exposure,
                        dose=dose,
                        sites=len(test),
                        trusts=len(labels),
                        flagged=int(flag.sum()),
                        **stats("rate_pct", 100 * (weights @ flag)),
                        **stats("gain_pp", 100 * (weights @ (flag - null))),
                        **stats("auc", pairs(arr)),
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = summarise(panel(forecast(*load())))
    assert np.allclose(d[d.dose == 0].auc, 0.5)
    assert (
        d[(d.score == "raw") & (d.solar == "actual")]
        .groupby(["group", "model"])
        .flagged.diff()
        .dropna()
        >= 0
    ).all()
    d.to_csv(HERE / "power.csv", index=False, float_format="%.7g")
    print(len(d), "aggregate rows")

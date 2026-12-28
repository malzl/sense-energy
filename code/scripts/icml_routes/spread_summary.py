"""Cross-check paired results in local aggregate logs. No individual forecasts."""

from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

LOG = Path("results/experiments/icml_routes")
KEYS = ["domain", "model", "task", "n"]


def read(stem):
    frames = []
    for path in sorted(LOG.glob(f"{stem}_*.txt")):
        rows = [
            s
            for s in path.read_text().splitlines()
            if s.startswith(("domain ", "Power ", "Weather ", "FEV ", "SENSE "))
        ]
        frames.append(pd.read_csv(StringIO("\n".join(rows)), sep=r"\s+"))
    df = pd.concat(frames).set_index(KEYS).sort_index()
    assert len(df) == 74 and df.index.is_unique and np.isfinite(df.to_numpy()).all()
    return df


def summary():
    initial, first, second = map(read, ("spread", "validate", "direction"))
    pd.testing.assert_index_equal(initial.index, first.index)
    pd.testing.assert_index_equal(first.index, second.index)
    np.testing.assert_allclose(first.errors, initial.past, atol=0.00006)
    np.testing.assert_allclose(first.half, initial.simple, atol=0.00006)
    for col in ("errors", "half", "cv"):
        np.testing.assert_allclose(first[col], second[col], atol=0.000006)
    np.testing.assert_allclose(second.direction, second.widen + second.narrow, atol=0.000002)
    assert np.all(
        first.oracle + 1.0e-6
        >= first[["errors", "raw", "cv", "half", "same", "last", "stable"]].max(1)
    )
    data = first.join(second[["direction", "tails", "widen", "narrow"]]).reset_index()
    names = ["errors", "half", "same", "last", "cv", "stable", "direction", "tails", "oracle"]
    print("Mean % reduction vs original model. Equal task weights within rows.")
    print(data.groupby(["domain", "model"])[names].mean().round(4).to_string())
    print("Value of current calibrated offsets relative to usual offset template.")
    for (p, m), g in initial.reset_index().groupby(["domain", "model"]):
        gain = 100 * (g.scaled - g.usual) / (100 - g.usual)
        print(p, m, "wins", int((gain > 0).sum()), "/", len(g), "mean", round(gain.mean(), 3))
    fev = data[data.domain == "FEV"]
    families = pd.read_csv(
        "results/papers/icml_forecast_audit/replication/tables/released_benchmark.csv"
    )
    f = fev.merge(
        families.assign(task=families.task_name.str.replace("/", "__"))[["task", "family"]],
        how="left",
        on="task",
        validate="many_to_one",
    )
    assert f.family.notna().all()
    for model, g in f.groupby("model"):
        print(model, "tasks", len(g), "families", g.family.nunique(), "later cases", g.n.sum())
        a = g[names]
        print(
            pd.DataFrame(
                [
                    a.median(),
                    (a > 0).sum(),
                    (a < 0).sum(),
                    a.min(),
                    a.max(),
                    g.groupby("family")[names].mean().mean(),
                    a[~g.task.str.contains("cumulative")].mean(),
                ],
                index=[
                    "median",
                    "wins",
                    "losses",
                    "minimum",
                    "maximum",
                    "family_mean",
                    "without_cumulative",
                ],
            )
            .round(4)
            .to_string()
        )
        print(
            "cv vs same", int((g.cv > g.same).sum()), "better", int((g.cv < g.same).sum()), "worse"
        )
        print("cv vs raw. Ties", int((g.cv == 0).sum()))
        print("tasks under one percent oracle improvement", int((g.oracle < 1.0).sum()))
        print("mean weight errors in same vs cv", g.w_same.mean(), g.w_cv.mean())

    matched = read("matched")
    pd.testing.assert_index_equal(first.index, matched.index)
    sides = read("sides")
    pd.testing.assert_index_equal(matched.index, sides.index)
    matched = matched.join(sides)
    matched["full_sides"] = 100 * (matched.full - matched.sides) / (100 - matched.sides)
    matched["sides_width"] = 100 * (matched.sides - matched.width) / (100 - matched.width)
    matched["sides_point"] = 100 * (matched.sides - matched.point) / (100 - matched.point)
    for pair in ("width_point", "full_point", "full_width", "update_full"):
        a, b = pair.split("_")
        gain = 100 * (matched[a] - matched[b]) / (100 - matched[b])
        np.testing.assert_allclose(matched[pair], gain, atol=0.000005)
    print("Matched quantile regressions. Suffix gives comparator, default is raw.")
    groups = matched.groupby(level=["domain", "model"])
    print(groups.mean().round(4).to_string())
    print("Task wins")
    print((matched > 0).groupby(level=["domain", "model"]).sum().to_string())
    print("FEV medians")
    print(matched.loc["FEV"].groupby(level="model").median().round(4).to_string())
    joined = matched.reset_index().merge(f[KEYS + ["family"]], on=KEYS, validate="one_to_one")
    assert len(joined) == 60 and joined.domain.eq("FEV").all()
    print("FEV means with equal weight on families")
    by_family = joined.groupby(["model", "family"])[list(matched.columns)].mean()
    print(by_family.groupby(level="model").mean().round(4).to_string())
    print("FEV means excluding cumulative UK COVID")
    rest = joined[~joined.task.str.contains("cumulative")]
    assert len(rest) == 58
    print(rest.groupby("model")[list(matched.columns)].mean().round(4).to_string())

    step = read("step")
    pd.testing.assert_index_equal(first.index, step.index)
    np.testing.assert_allclose(step["update"], matched["update"], atol=1e-6)
    np.testing.assert_allclose(step.slope - step.crossings, step["update"], atol=2e-6)
    assert step.fraction.between(0, 1).all()
    assert (step.best + 1e-6 >= step[["update", "half"]].max(1).clip(lower=0)).all()
    print("Moving towards the learned adjustment. Later labels, diagnostic only.")
    print(step.groupby(level=["domain", "model"]).mean().round(4).to_string())
    print("FEV medians")
    print(step.loc["FEV"].groupby(level="model").median().round(4).to_string())
    print("Number of tasks with positive initial gain, full gain, or initial gain only")
    count = pd.DataFrame(
        {
            "initial": step.slope > 0,
            "full": step["update"] > 0,
            "overshot": (step.slope > 0) & (step["update"] < 0),
        }
    )
    print(count.groupby(level=["domain", "model"]).sum().to_string())
    print("FEV median gain with hindsight among overshoots")
    overshot = step[count.overshot].loc["FEV"]
    print(overshot.groupby(level="model").best.median().round(4).to_string())


if __name__ == "__main__":
    summary()

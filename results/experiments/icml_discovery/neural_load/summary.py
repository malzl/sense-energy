"""Audit completeness and present equal-task comparisons of neural-prior results."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TASKS = ("proenfo_gfc12", "proenfo_gfc14", "proenfo_gfc17", "ercot_1H", "entsoe_1H")


def summarize():
    rows = []
    for prior in ("local", "chronos"):
        table = pd.read_csv(HERE / (prior + "_weekly.csv"))
        assert set(table.task) == set(TASKS)
        assert not table.duplicated(["task", "method", "ref", "metric", "family"]).any()
        assert np.isfinite(
            table[["mean", "ref_mean", "diff", "low", "high", "ratio", "skill"]].to_numpy()
        ).all()
        checks = table.groupby("task")
        assert checks.N.nunique().max() == 1 and checks.N.first().sum() == 570
        assert checks.series.first().sum() == 34
        unchanged = table.query('method=="history" and ref=="history"')
        assert unchanged.groupby(["task", "metric"])["mean"].nunique().max() == 1
        for (family, metric, ref), g in table.query('method=="adaptive"').groupby(
            ["family", "metric", "ref"]
        ):
            if ref == "adaptive":
                continue
            ratio = g.set_index("task").ratio.reindex(TASKS)
            assert len(g) == 5 and (ratio > 0).all()
            assert np.allclose(g.ratio, 1 - g.skill / 100)
            result = dict(
                prior=prior,
                family=family,
                metric=metric,
                ref=ref,
                median_ratio=ratio.median(),
                geometric_ratio=np.exp(np.log(ratio).mean()),
                min_skill=100 * (1 - ratio.max()),
                max_skill=100 * (1 - ratio.min()),
                task_wins=(ratio < 1).sum(),
                interval_wins=(g.high < 0).sum(),
                series_wins=g.negative.sum(),
                **dict(zip(TASKS, ratio, strict=True)),
            )
            rows.append(result)
    df = pd.DataFrame(rows)
    df["median_skill"] = 100 * (1 - df.median_ratio)
    df["geometric_skill"] = 100 * (1 - df.geometric_ratio)
    df.to_csv(HERE / "across_priors.csv", index=False)
    print(
        df.query(
            'ref=="energy_variogram_fit" and metric in ("scaled_mean","ramp","energy_variogram_mean")'
        )
        .round(4)
        .to_string(index=False)
    )
    alt = pd.read_csv(HERE / "alternative_history_audit.csv")
    assert alt.matched.sum() == alt.cases.sum() == 108491 and alt.future_records.sum() == 0
    assert len(alt) == 16
    cov = pd.concat([pd.read_csv(HERE / (task + "_chronos_chronology.csv")) for task in TASKS])
    assert cov.latest_context_days.min() >= 1 and cov.latest_error_days.min() >= 1
    assert cov.query('period=="test"').cases.sum() == 570
    cov.to_csv(HERE / "chronos_chronology.csv", index=False)


if __name__ == "__main__":
    summarize()

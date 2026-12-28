"""Equal-task summaries from paired.csv. Negative differences favour the budget mixture."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def summarize(t):
    assert not t.duplicated(["task", "ref"]).any()
    assert t.groupby("task").size().eq(5).all()
    assert t.groupby("task")["mean"].nunique().eq(1).all()
    assert t.groupby("task").first().N.sum() == 2699
    assert t.groupby("task").first().series.sum() == 49
    rows = []
    for group, tab in (
        ("all", t),
        ("fev", t[~t.task.isin(["neso", "europe"])]),
        ("extended", t[t.task.isin(["neso", "europe"])]),
    ):
        for ref, frame in tab.groupby("ref", sort=False):
            rows.append(
                dict(
                    group=group,
                    ref=ref,
                    tasks=len(frame),
                    lower_crps=(frame["diff"] < 0).sum(),
                    interval_below_zero=(frame.high < 0).sum(),
                    interval_above_zero=(frame.low > 0).sum(),
                    series=frame.series.sum(),
                    series_lower=frame.negative.sum(),
                    series_higher=frame.positive.sum(),
                    median_skill_pct=np.median(frame.skill),
                    mean_skill_pct=frame.skill.mean(),
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = pd.read_csv(HERE / "paired.csv")
    points = (
        d[["task", "N", "series", "blocks", "mean"]]
        .drop_duplicates()
        .set_index("task")
        .rename(columns={"mean": "budget"})
    )
    for key in ("joint_control", "scalar"):
        r = d[d.ref == key].set_index("task")
        points = points.join(
            r[["source", "ref_mean", "skill", "diff", "low", "high"]].add_prefix(key + "_")
        )
    points.to_csv(HERE / "tasks.csv")
    summary = summarize(d)
    print(summary.round(4).to_string(index=False))
    summary.to_csv(HERE / "summary.csv", index=False)
    print("Maximum absolute discrepancy", pd.read_csv(HERE / "audit.csv").abs_error.max())

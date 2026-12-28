"""Aggregate task-level results of the two-stage fits."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def summary():
    parts = []
    for path in sorted(HERE.glob("*_stacked.csv")):
        frame = pd.read_csv(path)
        key = frame.task.iloc[0]
        all_scores = frame.drop_duplicates(["method", "metric"]).pivot(
            index="method", columns="metric", values="mean"
        )

        def contrasts(label, frame=frame):
            d = frame[(frame.metric == "ramp") & (frame.ref == label)].set_index("method")
            return d[["diff", "low", "high", "skill", "negative"]].add_suffix("_vs_" + label)

        result = all_scores.join(contrasts("history")).join(contrasts("SOCC"))
        result["task"] = key
        result["series"] = frame.series.iloc[0]
        result["cases"] = frame.N.iloc[0]
        for k in ("protected20", "protected05", "peak_only"):
            np.testing.assert_equal(all_scores.loc[k, "peak"], all_scores.loc["SOCC", "peak"])
        for k in ("remaining", "reduction_crps", "changed", "realised", "max_change"):
            np.testing.assert_equal(all_scores.loc["protected20", k], all_scores.loc["SOCC", k])
        parts.append(result.reset_index())
    out = pd.concat(parts)
    assert len(out) == 30
    out.to_csv(HERE / "downstream_summary.csv", index=False, float_format="%.8g")
    print(
        out[
            [
                "task",
                "method",
                "energy",
                "variogram",
                "peak",
                "ramp",
                "total",
                "changed",
                "skill_vs_history",
                "skill_vs_SOCC",
                "low_vs_SOCC",
                "high_vs_SOCC",
                "negative_vs_SOCC",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    summary()

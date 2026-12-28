"""Condense task-level contrasts for the equal-pair and adjacent-pair searches."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def summary():
    rows = []
    for path in sorted(HERE.glob("*_comparisons.csv")):
        frame = pd.read_csv(path)
        against = frame[frame.ref == "history"]
        for method, d in against.groupby("method"):
            x = d.set_index("metric")
            z = frame[
                (frame.ref == "joint_fit") & (frame.method == method) & (frame.metric == "ramp")
            ]
            r = (
                frame[frame.metric == "ramp"]
                .query('method=="joint_fit" and ref=="history"')
                .iloc[0]
            )
            rows.append(
                dict(
                    task=x.task.iloc[0],
                    pair_weights="adjacent" if "_adjacent_" in path.name else "all",
                    method=method,
                    cases=int(r.N),
                    series=int(r.series),
                    weeks_per_series=int(r.N / r.series),
                    ramp_crps=x.loc["ramp", "mean"],
                    history_ramp_crps=r.ref_mean,
                    protected_ramp_crps=r["mean"],
                    protected_gain_on_ramp_pct=100 * (1 - r["mean"] / x.loc["ramp", "mean"]),
                    ramp_minus_protected=z["diff"].item() if len(z) else 0.0,
                    low=z.low.item() if len(z) else 0.0,
                    high=z.high.item() if len(z) else 0.0,
                    series_protected_better=int(z.positive.item()) if len(z) else 0,
                    energy_skill=x.loc["energy", "skill"],
                    variogram_skill=x.loc["variogram", "skill"],
                    peak_skill=x.loc["peak", "skill"],
                    mean_skill=x.loc["total", "skill"],
                    ramp_skill=x.loc["ramp", "skill"],
                    schedule_changed_pct=x.loc["changed", "mean"],
                    realised_difference=x.loc["realised", "diff"],
                    realised_low=x.loc["realised", "low"],
                    realised_high=x.loc["realised", "high"],
                )
            )
    all_scores = pd.DataFrame(rows)
    assert all_scores.task.nunique() == 5 and len(all_scores) == 50
    for _, q in all_scores.groupby("task"):
        primary = q[q.pair_weights == "all"].set_index("method")
        adjacent = q[q.pair_weights == "adjacent"].set_index("method")
        for method in ("joint_fit", "shuffle"):
            np.testing.assert_allclose(
                primary.loc[method, "ramp_crps"], adjacent.loc[method, "ramp_crps"]
            )
    all_scores.to_csv(HERE / "summary.csv", index=False, float_format="%.8g")
    print(all_scores[all_scores.method == "static"].round(4).to_string(index=False))
    mechanism = pd.read_csv(HERE / "ercot_mechanism.csv").set_index("method")
    for method, group in [("adjacent", "adjacent"), ("static", "all")]:
        row = all_scores[
            (all_scores.method == "static")
            & (all_scores.pair_weights == group)
            & (all_scores.task == "ercot_1H")
        ]
        np.testing.assert_allclose(
            row.ramp_crps.item(), mechanism.loc[method, "ramp_crps"], atol=1.0e-10, rtol=0.0
        )


if __name__ == "__main__":
    summary()

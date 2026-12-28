"""Aggregate seven tasks without pooling the overlapping recent British subset."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TASKS = (
    "neso",
    "europe",
    "proenfo_gfc12",
    "proenfo_gfc14",
    "proenfo_gfc17",
    "ercot_1H",
    "entsoe_1H",
)
ORDER = (
    "history",
    "free",
    "score_1",
    "score_5",
    "score_25",
    "score_100",
    "peak_only",
    "distance_1",
    "distance_5",
    "distance_25",
    "distance_100",
    "protected",
)


def report():
    rows = []
    for task in TASKS:
        frame = pd.read_csv(HERE / f"{task}_paired.csv")
        assert frame.task.eq(task).all()
        w = pd.read_csv(HERE / f"{task}_weights.csv")
        assert set(w.method) == set(ORDER)
        for period in frame.period.unique():
            tab = frame[frame.period == period]
            for method in ORDER:
                group = tab[tab.method == method]
                row = dict(
                    task=task,
                    period=period,
                    method=method,
                    N=int(group.N.iloc[0]),
                    series=int(group.series.iloc[0]),
                    blocks=int(group.blocks.iloc[0]),
                )
                for ref in ("history", "protected"):
                    d = group[group.ref == ref].set_index("metric")
                    assert not d.index.has_duplicates
                    for metric, v in d.iterrows():
                        if ref == "history":
                            row[metric] = v["mean"]
                        if metric in ("ramp", "peak", "total", "realised"):
                            prefix = metric + "_" + ref
                            row.update({prefix + "_" + x: v[x] for x in ("diff", "low", "high")})
                            if metric != "realised":
                                row[prefix + "_skill"] = 100 * (1 - v["mean"] / v.ref_mean)
                if method in ("history", "protected"):
                    assert (
                        row["peak_history_diff"]
                        == row["peak_w1"]
                        == row["changed"]
                        == row["strict"]
                        == 0.0
                    )
                rows.append(row)
    summary = pd.DataFrame(rows)
    assert np.isfinite(summary.select_dtypes("number")).all().all()
    summary.to_csv(HERE / "scores.csv", index=False)
    full = summary[summary.period == "full"]
    assert full[full.method == "history"].N.sum() == 2699
    metrics = (
        "ramp_history_skill",
        "peak_history_skill",
        "total_history_skill",
        "ramp_protected_skill",
        "peak_w1",
        "peak_changed",
        "changed",
        "strict",
    )
    result = []
    for group, sub in (("all", full), ("fev", full[full.task.isin(TASKS[2:])])):
        for method in ORDER:
            table = sub[sub.method == method]
            result.append(
                dict(
                    group=group,
                    method=method,
                    tasks=len(table),
                    **{k: table[k].median() for k in metrics},
                    **{f"{k}_min": table[k].min() for k in metrics},
                    **{f"{k}_max": table[k].max() for k in metrics},
                    both_improve=(
                        (table.ramp_history_skill > 1.0e-10) & (table.peak_history_skill > 1.0e-10)
                    ).sum(),
                    peak_worse=(table.peak_history_low > 1.0e-10).sum(),
                    peak_better=(table.peak_history_high < -1.0e-10).sum(),
                    ramp_better=(table.ramp_history_high < -1.0e-10).sum(),
                    realised_worse=(table.realised_history_high < -1.0e-10).sum(),
                    realised_better=(table.realised_history_low > 1.0e-10).sum(),
                )
            )
    med = pd.DataFrame(result)
    med.to_csv(HERE / "medians.csv", index=False)
    print(
        med.query('group=="all"')[
            [
                "method",
                *metrics,
                "both_improve",
                "peak_worse",
                "peak_better",
                "ramp_better",
                "realised_worse",
                "realised_better",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        full.query("task=='europe'")[
            [
                "method",
                "peak",
                "ramp",
                "total",
                "peak_w1",
                "changed",
                "strict",
                "realised_history_diff",
                "realised_history_low",
                "realised_history_high",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    short = [
        "# Soft penalties and exact protection",
        "",
        "The tables compare static mixtures with the historical joint forecast. Positive skill is a reduction in CRPS. Peak distance is the first Wasserstein distance between the new and historical peak distributions, in percentage points of mean load over the previous four weeks. A changed schedule differs in duration or start time. A strict change has a lower expected reduction under the original forecast than the original schedule.",
        "",
        "The table for all seven panels gives the median of each column with equal weight per panel. The separate British and European tables give the underlying scores. The last 40 British weeks are part of the full British panel.",
        "",
    ]
    labels = {
        "history": "Historical ranks",
        "free": "Unrestricted",
        "peak_only": "Peak only",
        "protected": "20% protection",
    }
    for kind, name in (("score", "Peak CRPS"), ("distance", "CDF distance")):
        for i in (1, 5, 25, 100):
            labels[f"{kind}_{i}"] = f"{name} × {i}"
    for label, table, relative in (
        ("Seven panels", med[med.group == "all"], True),
        ("Great Britain", full[full.task == "neso"], False),
        ("Europe", full[full.task == "europe"], False),
        ("Great Britain, last 40 weeks", summary[summary.period == "last40"], False),
    ):
        short.extend(["## " + label, ""])
        fields = ["peak", "total", "ramp"]
        names = ["Peak", "Mean", "Ramp"]
        if relative:
            fields = [x + "_history_skill" for x in fields]
            names = [x + " skill (%)" for x in names]
        else:
            names = [x + " CRPS" for x in names]
        fields += ["peak_w1", "changed", "strict"]
        names += ["Peak distance", "Changed (%)", "Strict (%)"]
        short.extend(["| Method | " + " | ".join(names) + " |", "|---|" + "---:|" * len(fields)])
        for _, r in table.iterrows():
            short.append(
                "| " + labels[r.method] + " | " + " | ".join(f"{r[f]:.3f}" for f in fields) + " |"
            )
        short.append("")
    (HERE / "results.md").write_text("\n".join(short) + "\n")


if __name__ == "__main__":
    report()

"""Cross-task geometric score ratios and leave-one-dataset-out rule selection."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
r = pd.read_csv(HERE / "scores.csv")
pairs = pd.read_csv(HERE / "paired.csv")
rows = []
selection = []
for (missing, metric), f in r[r.metric != "coverage"].groupby(["missing", "metric"]):
    idx = f.pivot(index=["task", "history"], columns="method", values="relative")
    a = np.log(idx / 100).groupby(level="task").mean()
    m = a.drop(index="SENSE")
    pool = [k for k in m if k != "Prior" and not k.startswith("Seed")]
    avg = m.mean()
    best = avg[pool].idxmin()
    if metric == "crps":
        for k, r0 in m.iterrows():
            target = m.drop(index=k)[pool].mean().idxmin()
            selection.append(
                dict(
                    missing=missing,
                    task=k,
                    selected=target,
                    selected_score=100 * np.exp(r0[target]),
                    learned_score=100 * np.exp(r0.Prior),
                    reduction=100 * (1 - np.exp(r0.Prior - r0[target])),
                )
            )
    for label, seg in [("public", avg), ("SENSE", a.loc["SENSE"])]:
        if label == "public" and metric == "crps":
            prior = pairs.query("task=='public' & omitted==@missing & history==0").set_index(
                "baseline"
            )
            np.testing.assert_allclose(
                100 * (1 - np.exp(seg.Prior - seg)),
                prior.loc[seg.index, "reduction"].values,
                atol=2e-6,
            )
        for k, v in seg.items():
            rows.append(
                dict(
                    panel=label,
                    missing=missing,
                    metric=metric,
                    method=k,
                    relative_to_BU=100 * np.exp(v),
                    reduction=100 * (1 - np.exp(seg.Prior - v)),
                    best_public=best,
                )
            )
pd.DataFrame(rows).to_csv(HERE / "aggregate.csv", index=False, float_format="%.7f")
s = pd.DataFrame(selection)
s.to_csv(HERE / "selection.csv", index=False, float_format="%.7f")
print(s.round(4).to_string(index=False))
for k, v in s.groupby("missing"):
    print(
        k,
        "learned reduction vs rule selected in other datasets",
        100 * (1 - np.exp(np.log(1 - v.reduction / 100).mean())),
    )

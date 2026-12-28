"""Differences in mean CRPS. Resample paired, contiguous calendar blocks.
Published panels are weighted equally per task, then across available histories.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def estimates(z):
    rng = np.random.default_rng(413)
    out = []
    rows = []
    for (name, miss, n), r in z.groupby(["task", "missing", "n"]):
        d = r.pivot(index=["unit", "day"], columns="method", values="crps")
        # Consecutive calendar blocks, 14 days for daily data and 4 weeks
        # for weekly data. Tourism spans only 16 forecast quarters.
        unit = pd.factorize(d.index.get_level_values("unit"))[0]
        if name == "SENSE":
            days = pd.to_datetime(d.index.get_level_values("day"))
            j = (days - days.min()).days.to_numpy() // 14
        else:
            width = 14 if name in ["m5", "favorita"] else 4
            j = np.arange(len(d)) // width
        blocks = rng.exponential(size=(3999, int(j.max() + 1)))
        clusters = rng.exponential(size=(3999, unit.max() + 1))
        clusters /= clusters.sum(axis=1, keepdims=True)
        a = np.zeros((4000, d.shape[1]))
        for u in range(clusters.shape[1]):
            take = unit == u
            x = d.to_numpy()[take]
            weights = blocks[:, j[take]]
            a[1:] += clusters[:, u, None] * np.log(weights @ x / weights.sum(1, keepdims=True))
            a[0] += np.log(x.mean(0)) / clusters.shape[1]
        q = d.columns.get_loc("Prior")
        gain = 100 * (1 - np.exp(a[:, q, None] - a))
        for k, m in enumerate(d.columns):
            low, high = np.percentile(gain[1:, k], [2.5, 97.5])
            out.append(
                dict(
                    task=name,
                    omitted=miss,
                    history=n,
                    baseline=m,
                    blocks=j.max() + 1,
                    reduction=gain[0, k],
                    low=low,
                    high=high,
                )
            )
        if name != "SENSE":
            frame = pd.DataFrame(a[:1], columns=d.columns)
            rows.append(frame.assign(task=name, history=n, omitted=miss))
    public = pd.concat(rows)
    for miss, table in public.groupby("omitted"):
        for n in [0, 4, 8, 32]:
            d = (
                table[(table.history == n) | (n == 0)]
                .drop(columns=["history", "omitted"])
                .groupby("task")
                .mean()
            )
            weights = rng.exponential(size=(3999, len(d)))
            weights = np.vstack([np.ones(len(d)), weights])
            weights /= weights.sum(axis=1, keepdims=True)
            gain = 100 * (
                1
                - np.exp(
                    weights @ (d.to_numpy()[:, d.columns.get_loc("Prior"), None] - d.to_numpy())
                )
            )
            for k, m in enumerate(d.columns):
                low, high = np.percentile(gain[1:, k], [2.5, 97.5])
                out.append(
                    dict(
                        task="public",
                        omitted=miss,
                        history=n,
                        baseline=m,
                        blocks=len(d),
                        reduction=gain[0, k],
                        low=low,
                        high=high,
                    )
                )
    pd.DataFrame(out).to_csv(HERE / "paired.csv", index=False, float_format="%.7f")

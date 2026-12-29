"""Distances between the entries of two public leaderboards, as a scale for differences in a probabilistic score
(PROTOCOL.md, study Q).

    python -I leaderboards.py <fev repository> <GIFT-Eval space> <out.csv>

Both standings are computed again from the published results. fev-bench (github.com/autogluon/fev,
benchmarks/fev_bench/results): scaled quantile loss of each task relative to Seasonal Naive, entries flagged as trained
on a dataset replaced by Chronos-Bolt, clipped to [0.01, 100], failures set to 1, geometric mean over tasks, as in
fev.leaderboard. GIFT-Eval (huggingface.co/spaces/Salesforce/GIFT-Eval, results/<entry>/all_results.csv): mean weighted
quantile loss of each configuration relative to Seasonal_Naive, geometric mean. The table lists every entry with its
error relative to the seasonal naive forecast, best first.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def fev(root):
    files = sorted((Path(root) / "benchmarks/fev_bench/results").glob("*.csv"))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    err = d.pivot_table(index="task_name", columns="model_name", values="SQL", aggfunc="first")
    leak = d.pivot_table(index="task_name", columns="model_name", values="trained_on_this_dataset", aggfunc="first")
    leak = leak.reindex_like(err).eq(1)  # a missing flag counts as not trained on the dataset
    rel = err.div(err["Seasonal Naive"], axis=0)
    rel = rel.where(~leak, rel["Chronos-Bolt"], axis=0).clip(0.01, 100).fillna(1.0)
    return np.exp(np.log(rel).mean(0))


def gift(root):
    parts = []
    for f in sorted((Path(root) / "results").glob("*/all_results.csv")):
        parts.append(pd.read_csv(f).assign(entry=f.parent.name))
    d = pd.concat(parts, ignore_index=True)
    d["dataset"] = d["dataset"].str.strip()
    loss = d.pivot_table(index="dataset", columns="entry", values="eval_metrics/mean_weighted_sum_quantile_loss", aggfunc="first")
    rel = loss.div(loss["Seasonal_Naive"], axis=0)
    return rel.apply(lambda v: float(np.exp(np.log(v.dropna()).mean())))


def distances(error):
    """Per cent above the first entry: the tenth entry, the median step between neighbours among the first ten."""
    e = np.sort(np.asarray(error))
    return 100 * (e[9] / e[0] - 1), 100 * np.median(e[1:10] / e[:9] - 1)


if __name__ == "__main__":
    fev_root, gift_root, out = sys.argv[1:4]
    rows = []
    for board, v in (("fev-bench", fev(fev_root)), ("GIFT-Eval", gift(gift_root))):
        v = v.sort_values()
        rows.append(pd.DataFrame(dict(board=board, rank=np.arange(1, len(v) + 1), entry=v.index, relative_error=v.to_numpy())))
        above = 100 * (v.to_numpy() / v.iloc[0] - 1)
        tenth, step = distances(v)
        print(f"{board}: {len(v)} entries, tenth {tenth:.3f}% above the first, median step {step:.3f}%, within 2.5, 4.6 and 9.3%:", [int((above <= b).sum()) for b in (2.5, 4.6, 9.3)])
    pd.concat(rows, ignore_index=True).to_csv(out, index=False, float_format="%.6g")

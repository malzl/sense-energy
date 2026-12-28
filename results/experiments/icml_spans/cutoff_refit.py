"""Refit nested spans on matched batches of clinical profiles on either side of 15 Jan 2025.

Requires the authorised 48-slot training and test arrays, ranked test histories and
the three full fits produced by data.py, score.py history and fit.py. All case
arrays and refits stay under local/nhs. Only group means and paired differences
leave the temporary directory.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import budget
import fit
import numpy as np
import pandas as pd
import score
import torch
from data import LOCAL, OUT, load
from peak_spans import STEP, T, gap

CUTOFF = (pd.Timestamp("2025-01-15") - pd.Timestamp("2024-06-01")).days


def matched(meta):
    """Match without replacement. Require all 28 earlier ranked errors to postdate cutoff."""
    before = meta.loc[meta.day <= CUTOFF].sort_values("day", ascending=False).copy()
    eligible = []
    for _, g in meta[meta.day > CUTOFF].groupby("j"):
        d = g.day.to_numpy()
        assert np.all(np.diff(d) > 0)
        # A previous target is a complete day with a recorded forecast.
        # If at least 28 such days are available by t-2, all rank donors are later than cutoff.
        eligible.extend(g.index[np.searchsorted(d, d - 2, side="right") >= 28])
    after = meta.loc[eligible].copy()
    for part in (before, after):
        part["idx"] = part.index
        part["position"] = part.groupby(["j", "week"]).cumcount()
    pairs = after.merge(before, on=["j", "week", "position"], validate="one_to_one")
    a, b = [np.sort(pairs["idx_" + s].to_numpy()) for s in ("y", "x")]
    assert len(a) == len(b) == len(after) == 7028
    cols = ["j", "week"]
    pd.testing.assert_series_equal(
        meta.loc[a].groupby(cols).size(), meta.loc[b].groupby(cols).size()
    )
    assert meta.loc[a].day.max() <= CUTOFF < meta.loc[b].day.min()
    return {"before": a, "after": b}


def initialise():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)


def job(args):
    target, idx = args
    if idx is not None:
        folder = Path(target) / "train"
        folder.mkdir(parents=True)
        for key in ("x", "label"):
            np.save(folder / (key + ".npy"), load("nhs", "train", key)[idx])
        for seed in score.SEEDS:
            fit.fit(target, "nested", seed)
    else:
        target = "nhs"
    xt = load("nhs", "test", "x")
    y = load("nhs", "test", "y")
    true = budget.reductions(y)
    truth_dur = score.span_cdf(load("nhs", "test", "label"))
    truth_gap = score.band(gap(y, score.FOUR))
    actual = {
        k: np.minimum(gap(y, k)[:, None, :] / (STEP * np.arange(1, 5)[None, :, None]), 1)
        for k in score.K
    }
    with np.load(LOCAL / "nhs/ranks.npz") as z:
        hist_dur = z["dur"]
        hist = {k: z["s" + str(k)] for k in score.K}
    results = []
    for seed in score.SEEDS:
        pred = fit.predict(target, "nested", seed, 100, xt)
        d = 0.5 * (score.span_cdf(pred) + hist_dur)
        p = score.mix({k: score.from_span(pred, k) for k in score.K}, hist)
        s = p[score.FOUR]
        duration = (24 / T) * (d * d - 2 * d * truth_dur + truth_dur).sum(2).mean(1)
        gap_score = 100 * STEP * (s * s - 2 * s * truth_gap + truth_gap).sum(1).mean(1)
        v = score.integral(p)
        metrics = score.policy(v, actual)
        estimates = [
            v[k][:, b] * cap for k, b, cap in zip(budget.WIDTH, [3, 1], budget.POWER, strict=True)
        ]
        joint = budget.evaluate(estimates, true)
        np.testing.assert_allclose(metrics["four"], joint["four_use"], atol=1e-8)
        results.append(dict(**metrics, duration=duration, gap=gap_score, joint_0=joint["joint_0"]))
    return budget.average(results)


def main():
    assert T == 48
    train, test = [pd.read_csv(LOCAL / "nhs" / part / "index.csv") for part in ("train", "test")]
    assert (len(train), len(test)) == (23640, 21240)
    subsets = matched(train)
    subsets["full"] = None
    with TemporaryDirectory(prefix="cutoff_", dir=LOCAL / "nhs") as tmp:
        jobs = [(str(Path(tmp) / k), v) for k, v in subsets.items()]
        with ProcessPoolExecutor(max_workers=3, initializer=initialise) as pool:
            result = dict(zip(subsets, pool.map(job, jobs), strict=True))
    # Reuse the published paired resampling routine, using "nested_mix" as its reference key.
    rows = []
    for ref in ("before", "full"):
        vals = {("nested_mix" if k == ref else k): v for k, v in result.items()}
        r = score.summarize(test, vals).replace({"nested_mix": ref})
        rows.append(r)
    scores = pd.concat(rows, ignore_index=True)
    scores["fitted_cases"] = scores.method.map(
        {k: len(v) if v is not None else len(train) for k, v in subsets.items()}
    )
    existing = pd.read_csv(OUT / "nhs_nhs_100_413-103-1709.csv")
    base = existing.query('method=="nested_mix" and ref=="history"').set_index("metric")
    full = scores.query('method=="full" and ref=="before"').set_index("metric")
    keys = ["duration", "gap", "nine", "four"]
    np.testing.assert_allclose(full.loc[keys, "mean"], base.loc[keys, "mean"], atol=1e-7)
    assert round(full.loc["joint_0", "mean"], 2) == 5.45
    print(
        scores.loc[:, ["method", "metric", "ref", "mean", "diff", "low", "high"]].to_string(
            index=False
        )
    )
    scores.to_csv(OUT / "cutoff_refit.csv", index=False)


if __name__ == "__main__":
    main()

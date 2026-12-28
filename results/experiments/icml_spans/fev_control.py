"""Test peak decisions with identical empirical marginals on official fev windows."""

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from fev_peaks import MANIFEST, panel, read, source


def official(task, marginal, obs, w):
    config = MANIFEST["tasks"][task]
    with tempfile.TemporaryDirectory() as temp:
        cache = Path(temp)
        mirror = cache / "data" / task
        mirror.mkdir(parents=True)
        src = source(task).absolute()
        (mirror / src.name).symlink_to(src)
        os.environ.update(
            FEV_DATASETS_PREFIX=str(cache / "data"),
            HF_HOME=temp,
            HF_DATASETS_CACHE=str(cache / "datasets"),
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            HF_DATASETS_DISABLE_PROGRESS_BARS="1",
        )
        import fev

        assert fev.__version__ == "0.10.0"
        benchmark = fev.Task(**config["config"])
        assert benchmark.task_name == task and benchmark.window_step_size == benchmark.horizon
        truth = []
        preds = []
        for i, win in enumerate(benchmark.iter_windows(num_proc=1)):
            data = win.get_ground_truth()
            ids = data.data.table["id"].to_pylist()
            assert ids == sorted(ids) and len(ids) == len(set(ids)) == config["series"]
            truth.append(np.stack([np.asarray(row["target"], dtype="<f8") for row in data]))
            levels = benchmark.quantile_levels
            pred = np.quantile(marginal[i::w], levels, axis=1)
            preds.append(
                [
                    {
                        "predictions": pred[4, j],
                        **{str(q): pred[k, j] for k, q in enumerate(levels)},
                    }
                    for j in range(len(ids))
                ]
            )
        targets = np.stack(truth, axis=1)
        assert hashlib.sha256(targets.tobytes()).hexdigest() == config["target_sha256"]
        np.testing.assert_array_equal(targets.reshape(obs.shape), obs)
        report = benchmark.evaluation_summary(preds, model_name="Historical trajectories")
        assert report["num_forecasts"] == len(obs)
        assert np.isfinite(report["SQL"])
        return report["SQL"]


def run(task):
    from data import OUT, load
    from peak_spans import STEP, T, gap
    from score import FOUR, K, band, integral, path_summary, policy, span_cdf

    domain = "fev_" + task
    items, first, w = read(task)
    y = load(domain, "test", "y")
    paths = load(domain, "test", "daily")
    truth = []
    means = []
    # Recreate the test tensors and verify the scale of each forecast without test labels.
    for raw, _ in items:
        for i in range(len(raw) - w, len(raw)):
            past = raw[:i]
            prior = past[(np.isfinite(past) & (past >= 0)).all(axis=1)][-28:]
            assert np.array_equal(prior[-1], raw[i - 1])
            truth.append(raw[i])
            means.append(prior.mean())
    truth, means = np.stack(truth), np.asarray(means)
    np.testing.assert_array_equal(y, truth / means[:, None])
    rebuilt = list(panel(items, first, w, False))
    np.testing.assert_array_equal(paths, np.concatenate([r[3] for r in rebuilt]))
    prev = load(domain, "test", "alt")[:, -1:, :]
    np.testing.assert_array_equal(
        prev[:, 0], np.stack([r[-w - 1 : -1] for r, _ in items]).reshape(y.shape) / means[:, None]
    )
    marginals = np.sort(paths, axis=1)
    sql = official(task, marginals * means[:, None, None], truth, w)
    print("official SQL", sql, flush=True)
    label = span_cdf(load(domain, "test", "label"))
    target = {
        k: np.minimum(gap(y, k)[:, None, :] / (STEP * np.arange(1, 5)[None, :, None]), 1) for k in K
    }
    gt = band(gap(y, FOUR))
    rows = []

    def score(name, values, seed=0):
        if name != "previous":
            # Equality for every observation and rank implies identical fev input, incl. all quantiles.
            np.testing.assert_array_equal(np.sort(values, axis=1), marginals)
        blocks = [path_summary(values[i : i + 128]) for i in range(0, len(y), 128)]
        f = np.concatenate([a for a, _ in blocks])
        p = {k: np.concatenate([b[k] for _, b in blocks]) for k in K}
        gap_s = p[FOUR]
        result = policy(integral(p), target)
        row = dict(
            method=name,
            seed=seed,
            N=len(y),
            series=len(items),
            windows=w,
            steps=T,
            sql=sql if name != "previous" else np.nan,
            duration=(24 / T) * (f * f - 2 * f * label + label).sum(2).mean(),
            gap=100 * STEP * (gap_s * gap_s - 2 * gap_s * gt + gt).sum(1).mean(),
            nine=result["nine"].mean(),
        )
        print(row, flush=True)
        rows.append(row)

    score("previous", prev)
    score("history", paths)
    score("sorted", marginals)
    for seed in range(10):
        score("permuted", np.random.default_rng(seed).permuted(paths, axis=1), seed)
    pd.DataFrame(rows).to_csv(OUT / (domain + "_marginals.csv"), index=False)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for dataset in MANIFEST["tasks"]:
            subprocess.run([sys.executable, "-Bu", __file__, dataset], check=True)
    else:
        task = sys.argv[1]
        os.environ["SPANS_SLOTS"] = str(MANIFEST["tasks"][task]["config"]["horizon"])
        run(task)

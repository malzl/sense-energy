"""Exploratory comparison of threshold feedback and scheduled blocks.

Run with no arguments for synthetic checks, or append nhs electricity to
read the local panels and write only paired aggregate differences here.
The two forecast options use the same test observations. The strictly
historical version uses only complete days through t-2. The original clinical
trajectory version also uses the archived quantiles issued at 16:30 on t-1.
"""

import os
import sys
from pathlib import Path

os.environ.update(
    NUMBA_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    SPANS_SLOTS="48",
)
import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))
from budget import reductions  # noqa: E402
from dispatch import choose, threshold  # noqa: E402
from score import summarize  # noqa: E402

B = 0.8  # power summed over half-hours, i.e. 0.4 mean-power hours
P = 0.2
T = 48


@njit
def curve(a, h, lag):
    """Mean reduction over a set of training or forecast profiles.

    The suffix maximum is only a scoring shortcut after exhaustion. It
    cannot affect a decision. A separate forward implementation checks it.
    """
    scores = np.zeros(len(h))
    suffix = np.zeros(T + 1)
    for row in a:
        for i in range(T - 1, -1, -1):
            suffix[i] = max(row[i], suffix[i + 1])
        for j, level in enumerate(h):
            if level >= suffix[0]:
                break
            cap, after = B, 0.0
            for i in range(T):
                obs = row[i - lag] if i >= lag else 0.0
                draw = min(max(obs - level, 0.0), P, cap)
                cap -= draw
                after = max(after, row[i] - draw)
                if cap <= 0.0:
                    after = max(after, suffix[i + 1])
                    break
            scores[j] += suffix[0] - after
    return scores / len(a)


@njit
def train(a, lag=0):
    # Candidate range set from training/forecast profiles only.
    grid = np.linspace(0.0, a.max(), 401)
    scores = curve(a, grid, lag)
    best = np.flatnonzero(scores >= scores.max() - 1e-12)[-1]
    sub = scores[::2]
    coarse = np.flatnonzero(sub >= sub.max() - 1e-12)[-1]
    return grid[best], grid[2 * coarse]


@njit
def daily(a):
    choices = np.empty((len(a), 2))
    for j in range(len(a)):
        choices[j, 0], choices[j, 1] = train(a[j])
    return choices


def forward(y, h, lag=0):
    """Observe y[i] or y[i-1] at step i. No recharge or export credit.

    In the lagged rule, reserve the command before the interval, debit it
    even if actual import is smaller, and clip net import at zero.
    """
    h = np.broadcast_to(h, len(y))
    remaining, peak = np.full(len(y), B), np.zeros(len(y))
    draws = np.zeros_like(y)
    for i, current in enumerate(y.T):
        observed = y[:, i - lag] if i >= lag else 0.0
        action = np.minimum(remaining, np.clip(observed - h, 0, P))
        remaining -= action
        draws[:, i] = action
        peak = np.maximum(peak, current - action)
    assert draws.min() >= 0 and draws.max() <= P and draws.sum(1).max() <= B + 1e-10
    if lag == 0:
        assert (draws <= y).all()
    return 100 * (y.max(1) - peak), 100 * draws.sum(1) / B


def target(y, h, r):
    """Exact event that the realised reduction reaches r>0."""
    peak = y.max(1)
    z = peak - r
    need = np.minimum(P, np.maximum(0.0, y - h[:, None]))
    last = T - 1 - (y[:, ::-1] > z[:, None]).argmax(1)
    prior = ((np.arange(T)[None, :] < last[:, None]) * need).sum(1)
    total = prior + y[np.arange(len(y)), last] - z
    return (h <= z) & (r <= P) & (total <= B)


def checks():
    # Identical levels above every threshold, including all span endpoints.
    a = [0.8, 0.8, 0.8, 0.7, 1.0, 0.0, 0.8]
    b = [0.8, 0.8, 0.8, 0.0, 1.0, 0.7, 0.8]
    low = [0.0, 0.0, 0.0, 0.0, 0.7, 0.0, 0.0]
    x = np.pad(np.array([a, b, low]), ((0, 0), (0, T - 7)))
    np.testing.assert_array_equal(np.sort(x[0]), np.sort(x[1]))
    for h in np.arange(0.0, 1.0, 0.01):
        spans = [np.flatnonzero(row > h)[[0, -1]] for row in x[:2]]
        np.testing.assert_array_equal(*spans)
    np.testing.assert_allclose(forward(x, 0.5)[0], [0, 20, 20], atol=1e-10)
    np.testing.assert_allclose(forward(x, 0.8)[0], [20, 20, 0], atol=1e-10)
    rng = np.random.default_rng(413)
    y = rng.uniform(0.0, 1.4, (4096, T))
    y[::2] = np.round(y[::2], 1)
    h, r = rng.uniform(0.0, 1.5, len(y)), rng.uniform(0.0001, 0.25, len(y))
    observed = forward(y, h)[0] / 100.0
    np.testing.assert_array_equal(target(y, h, r), observed >= r)
    for lag in (0, 1):
        grid = np.linspace(0.0, 1.5, 31)
        direct = np.array([forward(y[:128], level, lag)[0].mean() / 100.0 for level in grid])
        np.testing.assert_allclose(curve(y[:128], grid, lag), direct, atol=1e-12)
    print("Counterexample and 4096 last-exceedance checks passed.", flush=True)


def raw_history(domain, meta, y):
    """Construct historical paths with a full-day gap for both panels."""
    if domain == "nhs":
        with np.load(BASE.parent / "hospital_forecast_v2/panel.npz") as data:
            raw = data["y"].reshape(-1, T, 77).transpose(0, 2, 1).astype(float)
            dates = pd.DatetimeIndex(data["day"][::T])
            raw[data["clock_change"][::T].astype(bool)] = np.nan
        start = cutoff = dates.searchsorted("2025-06-01")
    else:
        with np.load(BASE.parent / "icml_public/electricity.npz") as data:
            raw = data["y"].astype(float)
            dates = pd.DatetimeIndex(data["dates"])
        start, cutoff = 0, dates.searchsorted("2013-01-01") - 1
    assert (np.diff(dates.values) == np.timedelta64(1, "D")).all()
    weekend = np.asarray(dates.dayofweek >= 5)
    matched = np.empty((len(y), 28, T))
    fallback = np.zeros(len(y), dtype=bool)
    for j, rows in meta.groupby("j").indices.items():
        valid = np.flatnonzero((np.isfinite(raw[:, j]) & (raw[:, j] >= 0)).all(axis=1))
        scale = raw[valid[valid < cutoff], j].mean()
        targets = meta.day.to_numpy()[rows] + start
        assert cutoff <= targets.min() - 1
        np.testing.assert_allclose(y[rows], raw[targets, j] / scale, rtol=0, atol=1e-11)
        end = np.searchsorted(valid, targets - 2, side="right")
        assert (end >= 28).all()
        chosen = valid[end[:, None] + np.arange(-28, 0)]
        assert (chosen <= targets[:, None] - 2).all()
        ix = []
        for days, t, row in zip(chosen, targets, rows, strict=True):
            same = days[weekend[days] == weekend[t]]
            if len(same) < 3:
                assert domain == "nhs"
                fallback[row] = True
                same = days
            ix.append(same[np.floor((np.arange(28) + 0.5) * len(same) / 28).astype(int)])
        matched[rows] = raw[np.stack(ix), j] / scale
    print("Insufficient day type matches, using all 28 dates", fallback.sum(), flush=True)
    return matched, fallback


def intervals(domain, meta, data, sample):
    rows = []
    for name in data:
        refs = ["block_t2"]
        if name.startswith("rolling_") and not name.endswith("coarse"):
            refs += ["fixed", name + "_coarse"]
        if name in ("fixed", "lag_fixed", "rolling_archive", "oracle"):
            refs += ["block_archive"]
        if name == "oracle":
            refs += ["fixed", "rolling_t2", "block_oracle"]
        if name == "fixed":
            refs += ["fixed_coarse", "lag_fixed"]
        for ref in dict.fromkeys(refs):
            if name == ref or ref not in data:
                continue
            result = summarize(
                meta, {"a": {"reduction": data[name]}, "history": {"reduction": data[ref]}}
            )
            row = result[result.method == "a"].copy()
            row["method"], row["ref"], row["domain"], row["sample"] = name, ref, domain, sample
            row["ref_mean"] = row["mean"] - row["diff"]
            rows.append(row)
    table = pd.concat(rows, ignore_index=True)
    old = pd.read_csv(BASE / "summaries" / f"dispatch_{domain}.csv")
    for method, ref in [
        ("block_archive", "history"),
        ("block_oracle", "hindsight"),
        ("oracle", "threshold"),
    ]:
        v = old[(old["sample"] == sample) & (old.setting == "either") & (old.method == ref)]
        means = pd.Series(data[method]).groupby(meta.j.to_numpy()).mean()
        np.testing.assert_allclose(means.mean(), v["mean"].iloc[0], rtol=0, atol=1e-8)
    return table


def run(domain):
    print(domain, flush=True)
    root = BASE / "local" / domain
    test = pd.read_csv(root / "test/index.csv")
    trainmeta = pd.read_csv(root / "train/index.csv")
    train_y = np.load(root / "train/y.npy", mmap_mode="r")
    y = np.load(root / "test/y.npy", mmap_mode="r")
    archive = np.load(root / "test/daily.npy", mmap_mode="r")
    offset = 365 if domain == "nhs" else 0
    eligible = trainmeta.day <= offset + test.day.min() - 2
    assert eligible.sum() == (23640 if domain == "nhs" else 23168)
    assert np.isfinite(train_y).all() and np.isfinite(y).all()
    truth = reductions(y)
    out = {"block_oracle": choose(truth, truth)["either"], "oracle": threshold(y, P)}
    # The worst of the power and energy limits is attained by choosing
    # the hindsight threshold itself, without spending earlier below it.
    hstar = np.maximum(0.0, y.max(1) - out["oracle"] / 100.0)
    np.testing.assert_allclose(forward(y, hstar)[0], out["oracle"], atol=1e-9, rtol=0)
    fixed = np.empty((len(test), 3))
    for j, rows in test.groupby("j").indices.items():
        prev = train_y[eligible & (trainmeta.j == j)]
        fixed[rows, :2] = train(prev)
        fixed[rows, 2] = train(prev, 1)[0]
    for i, name in enumerate(("fixed", "fixed_coarse", "lag_fixed")):
        out[name] = forward(y, fixed[:, i], int(i == 2))[0]
    history, fallback = raw_history(domain, test, y)
    if domain == "electricity":
        np.testing.assert_array_equal(history, archive)
    for name, paths in [("t2", history), ("archive", archive)]:
        print(domain, name, flush=True)
        if domain == "electricity" and name == "archive":
            out["block_archive"] = out["block_t2"]
            continue
        out["block_" + name] = choose(reductions(paths), truth)["either"]
        cut = daily(paths)
        for i, suffix in enumerate(["", "_coarse"]):
            out["rolling_" + name + suffix] = forward(y, cut[:, i])[0]
    for name, val in out.items():
        assert (val >= -1e-9).all() and (val <= out["oracle"] + 1e-9).all(), name
    tables = [intervals(domain, test, out, "full")]
    if domain == "nhs":
        a = test.acute.to_numpy()
        tables.append(intervals(domain, test[a], {k: v[a] for k, v in out.items()}, "acute"))
    df = pd.concat(tables, ignore_index=True)
    df["train_N"] = int(eligible.sum())
    df["fallback_N"] = int(fallback.sum())
    if domain == "nhs":
        df.loc[df["sample"] == "acute", "fallback_N"] = int(fallback[a].sum())
        df.loc[df["sample"] == "acute", "train_N"] = int((trainmeta.acute & eligible).sum())
    print(
        df.query("ref=='block_t2'")[["sample", "method", "mean", "ref_mean", "diff", "low", "high"]]
        .round(4)
        .to_string(index=False),
        flush=True,
    )
    df.to_csv(HERE / f"online_{domain}.csv", index=False, mode="x")


if __name__ == "__main__":
    checks()
    for task in sys.argv[1:]:
        assert task in ("nhs", "electricity")
        run(task)

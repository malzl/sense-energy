"""Small CPU screen of an outcome-wise ranked probability score correction.

Each series has its own sequence of overlapping forecast origins. Input paths are
public and local. No training or cross-series borrowing. Prints aggregates only.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HUB = Path.home() / ".cache/huggingface/hub"
FEV = HUB / "datasets--autogluon--fev_datasets/snapshots/d3e7e720f4158eab03ebcb021f1cce779cd92acc"
C3 = HUB / "models--amazon--chronos-3-tiny/snapshots/54f1ce6f9b179e4d276c025ba91ccb17c93df235"
HISTORY, LEADS, ORIGINS = 128, 8, 14


def valid(v):
    # Sorting and clipping cannot increase squared distance to any outcome CDF.
    return np.sort(v.clip(0, 1), axis=-1)


def repair(current, branches):
    """Update all current CDFs and the contingent CDFs for the next issue.

    Shapes are (batch, horizon, cap) and (batch, cap+1, horizon, cap).
    The last lead of the next issue is new, hence untouched.
    """
    n, h, c = current.shape
    q, a = current[:, 0], current[:, 1:].reshape(n, -1)
    k = branches[:, :, :-1].reshape(n, c + 1, -1)
    d = k[:, :-1] - k[:, 1:]
    delta = a - k[:, -1] - np.einsum("bij,bi->bj", d, q)
    # Solve (2I + D^T D) u = delta in the smaller next-outcome dimension.
    dt = d.transpose(0, 2, 1)
    v = np.linalg.solve(2 * np.eye(c) + d @ dt, d @ delta[..., None])
    u = (delta - (dt @ v)[..., 0]) / 2
    gain = (u * delta).sum(axis=1)
    out, future = current.copy(), branches.copy()
    out[:, 0] += v[..., 0]
    out[:, 1:] -= u.reshape(n, h - 1, c)
    future[:, :, :-1] += u.reshape(n, 1, h - 1, c)
    return valid(out), valid(future), gain


def subset(current, budget):
    p = np.diff(current[:, 0], prepend=0, append=1)
    return np.argsort(-p, axis=1, kind="stable")[:, :budget]


def limited(current, indices, reports):
    """Only listed branches are known. Apply the returned shift after X arrives."""
    from scipy.optimize import isotonic_regression

    n, h, c = current.shape
    r = np.arange(n)[:, None]
    mass = np.diff(current[:, 0], prepend=0, append=1)
    known = mass[r, indices]
    a = current[:, 1:]
    residual = a - np.einsum("bx,bxhc->bhc", known, reports)
    # Project onto the product of ordered CDF cones, each of total mass at
    # most the missing probability. Subtract this closest possible completion.
    direction = np.empty_like(residual)
    for i, size in enumerate((1 - known.sum(1)).clip(0, 1)):
        for j in range(h - 1):
            z = residual[i, j]
            direction[i, j] = z - isotonic_regression(z).x.clip(0, size)
    # The worst unknown branch is a point mass for each target separately.
    suffix = direction[:, :, ::-1].cumsum(-1)
    worst = suffix.max(-1).clip(0).sum(-1)
    costs = np.repeat(worst[:, None], c + 1, axis=1)
    costs[r, indices] = np.einsum("bxhc,bhc->bx", reports, direction)
    w = costs[:, :-1] - costs[:, 1:]
    margin = (a * direction).sum((1, 2)) - (mass * costs).sum(1)
    np.testing.assert_allclose(margin, (direction**2).sum((1, 2)), atol=1e-10)
    norm = 2 * (direction**2).sum((1, 2)) + (w**2).sum(1)
    step = np.divide(margin, norm, out=np.zeros(n), where=norm > 1e-20)
    shift = direction * step[:, None, None]
    out = current.copy()
    out[:, 0] += w * step[:, None]
    out[:, 1:] -= shift
    return valid(out), shift, step * margin


def check():
    rng = np.random.default_rng(42)
    n, h, c = 7, 3, 5
    p = valid(rng.random((n, h, c)))
    b = valid(rng.random((n, c + 1, h, c)))
    out, nxt, gain = repair(p, b)
    assert (gain > 0).all()
    ids = subset(p, 3)
    partial, shift, floor = limited(p, ids, b[np.arange(n)[:, None], ids, :-1])
    assert (floor > 0).any()
    for x, y, z in np.ndindex(c + 1, c + 1, c + 1):
        target = np.arange(c)[None, :] >= np.array([x, y, z])[:, None]
        before = (p - target) ** 2
        after = (out - target) ** 2
        before[:, 1:] += (b[:, x, :-1] - target[1:]) ** 2
        after[:, 1:] += (nxt[:, x, :-1] - target[1:]) ** 2
        assert np.all((before - after).sum((1, 2)) >= gain - 1e-10)
        after = (partial - target) ** 2
        after[:, 1:] += (valid(b[:, x, :-1] + shift) - target[1:]) ** 2
        assert np.all((before - after).sum((1, 2)) >= floor - 1e-10)
    p[:, 1:] = np.einsum("bx,bxhc->bhc", np.diff(p[:, 0], prepend=0, append=1), b[:, :, :-1])
    out, nxt, gain = repair(p, b)
    np.testing.assert_allclose(out, p, atol=1e-12)
    np.testing.assert_allclose(nxt, b, atol=1e-12)
    np.testing.assert_allclose(gain, 0, atol=1e-12)
    _, _, floor = limited(p, ids, b[np.arange(n)[:, None], ids, :-1])
    np.testing.assert_allclose(floor, 0, atol=1e-12)


def panel(name, cap):
    f = Path(os.environ.get("FEV_DATA", FEV)) / name / "train-00000-of-00001.parquet"
    a = pq.read_table(f, columns=["target"]).column(0)
    width = HISTORY + ORIGINS + LEADS - 1
    rows = []
    for idx in np.random.default_rng(2512).permutation(len(a)):
        z = a[int(idx)].values.to_numpy()[-width:]
        if len(z) == width and np.isfinite(z).all():
            rows.append(z)
        if len(rows) == 64:
            break
    y = np.stack(rows)
    if name.startswith("LOOP"):
        # A fixed 0 to 80 speed scale with cap+1 states.
        y = np.rint(y * cap / 80)
    assert (y >= 0).all() and (y == np.rint(y)).all()
    return np.minimum(y, cap).astype(int)


def predictor(model, cap):
    import torch

    if model == "bolt":
        from chronos import ChronosBoltPipeline

        pipe = ChronosBoltPipeline.from_pretrained(
            os.getenv("BOLT_TINY", "/tmp/sense-icml27-bolt"), device_map="cpu"
        )
        levels = np.arange(1, 10) / 10
    else:
        from chronos import Chronos3Pipeline

        pipe = Chronos3Pipeline.from_pretrained(
            os.getenv("C3_TINY", str(C3)), device_map="cpu", dtype=torch.float32
        )
        levels = np.array(pipe.quantiles)
    weights = np.diff(np.r_[0, (levels[1:] + levels[:-1]) / 2, 1])

    def predict(history):
        result = []
        for batch in torch.as_tensor(history, dtype=torch.float32).split(128):
            if model == "bolt":
                q = pipe.predict(batch, prediction_length=LEADS)
            else:
                q = torch.cat(
                    pipe.predict(batch[:, None, :], prediction_length=LEADS, cross_learning=False)
                )
            # The empirical distribution of rounded, capped quantiles. Each
            # quantile represents its interval between probability midpoints.
            atoms = np.rint(q.numpy()).clip(0, cap)
            result.append(np.einsum("bqhk,q->bhk", atoms[..., None] <= np.arange(cap), weights))
        return np.concatenate(result)

    return predict


def run(y, predict, cap):
    n = len(y)
    old = predict(y[:, :HISTORY])
    current = old.copy()
    gain = np.zeros(n)
    budgets = [k for k in (1, 2, 4) if k <= cap]
    prior = {k: old.copy() for k in budgets}
    floors = {k: np.zeros(n) for k in budgets}
    scores = []
    for t in range(HISTORY, HISTORY + ORIGINS):
        direct = old.copy()
        if t < HISTORY + ORIGINS - 1:
            inputs = np.empty((n, cap + 1, HISTORY))
            inputs[:, :, :-1] = y[:, None, t - HISTORY + 1 : t]
            inputs[:, :, -1] = np.arange(cap + 1)
            branches = predict(inputs.reshape(-1, HISTORY)).reshape(n, cap + 1, LEADS, cap)
            corrected, future, step = repair(current, branches)
            gain += step
            shifts = {}
            for k in budgets:
                # Mask a complete replay to compare budgets on identical model
                # outputs. No unqueried value is passed into limited().
                idx = subset(prior[k], k)
                seen = branches[np.arange(n)[:, None], idx, :-1]
                prior[k], shifts[k], lower = limited(prior[k], idx, seen)
                floors[k] += lower
            # Ordinary mixing with the integrated next forecast, same queries.
            weights = np.diff(old[:, 0], prepend=0, append=1)
            mix = np.einsum("bx,bxhc->bhc", weights, branches[:, :, :-1])
            direct[:, 1:] = (old[:, 1:] + mix) / 2
        else:
            corrected = current
        target = y[:, t : t + LEADS, None] <= np.arange(cap)
        scores.append(((np.stack([old, corrected, direct, *prior.values()]) - target) ** 2).sum(-1))
        if t < HISTORY + ORIGINS - 1:
            # Only here is the next reading revealed to the procedure.
            old = branches[np.arange(n), y[:, t]]
            current = future[np.arange(n), y[:, t]]
            for k in budgets:
                prior[k] = old.copy()
                prior[k][:, :-1] = valid(old[:, :-1] + shifts[k])
    raw, fix, mix, *limited_scores = np.stack(scores).sum(0)
    np.testing.assert_array_less(gain - 1e-9, (raw - fix).sum(-1))
    results = dict(
        series=n,
        top_state=(y[:, HISTORY:] == cap).mean(),
        raw_rps=raw.mean() / ORIGINS,
        certified_pct=100 * gain.sum() / raw.sum(),
        repaired_pct=100 * (raw - fix).sum() / raw.sum(),
        simple_mix_pct=100 * (raw - mix).sum() / raw.sum(),
        lead1_pct=100 * (raw - fix)[:, 0].sum() / raw[:, 0].sum(),
        worse_leads=int((raw.sum(0) < fix.sum(0)).sum()),
    )
    for k, score in zip(budgets, limited_scores, strict=True):
        np.testing.assert_array_less(floors[k] - 1e-9, (raw - score).sum(-1))
        results[f"floor{k}_pct"] = 100 * floors[k].sum() / raw.sum()
        results[f"gain{k}_pct"] = 100 * (raw - score).sum() / raw.sum()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["bolt", "c3", "check"], default="check")
    parser.add_argument("--cap", type=int, default=8)
    args = parser.parse_args()
    check()
    if args.model != "check":
        forecast = predictor(args.model, args.cap)
        for name in ["m5/1D", "hospital_admissions/1D", "LOOP_SEATTLE/1H"]:
            res = run(panel(name, args.cap), forecast, args.cap)
            print(
                args.model,
                args.cap,
                name,
                " ".join(f"{key}={value:.6g}" for key, value in res.items()),
                flush=True,
            )

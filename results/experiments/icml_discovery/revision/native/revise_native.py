"""Refit the eight ramp revisions, starting from the 112 PathFM trajectories."""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from score_native import PUBLIC, inputs


@njit(cache=True)
def passes(a, threshold, goals):
    # The original ordering needs to be computed only once for each column.
    n, m, t = a.shape
    out = np.empty((n, 7, m, t))
    for k in range(n):
        tmp = np.empty(m)
        order = np.empty((t, m), dtype=np.int64)
        start = np.zeros(t, dtype=np.int64)
        keep = np.empty((t, m), dtype=np.bool_)
        for i in range(t):
            keep[i] = a[k, :, i] >= threshold[k]
            pos = 0
            for j in np.argsort(a[k, :, i])[::-1]:
                if not keep[i, j]:
                    order[i, pos] = j
                    pos += 1
            start[i] = pos
        for u in range(7):
            z = out[k, u]
            z[:] = a[k] if u == 0 or u >= 4 else out[k, u - 1]
            for _sweep in range(1 if u >= 4 or u == 0 else 2 ** (u - 1)):
                for offset in (0, 1):
                    for i in range(offset, t, 2):
                        fixed = keep[i].copy()
                        for j in range(m):
                            if u >= 4:
                                tmp[j] = goals[k, u - 4, j, i]
                            else:
                                tmp[j] = (z[j, i - 1] if i > 0 else 0.0) + (
                                    z[j, i + 1] if i < t - 1 else 0.0
                                )
                        for r in range(start[i]):
                            v = a[k, order[i, r], i]
                            idx = -1
                            for b in range(m):
                                if (
                                    not fixed[b]
                                    and threshold[k, b] > v
                                    and (idx == -1 or tmp[b] > tmp[idx])
                                ):
                                    idx = b
                            assert idx >= 0
                            z[idx, i] = v
                            fixed[idx] = True
    return out


def generate(z, seed, study, check):
    n, m, t = z.shape
    assert (m, t) == (112, 168)
    groups = 4
    a = z.reshape(n * groups, 28, t)
    g = np.random.default_rng(seed + 7).normal(size=a.shape)
    goals = np.stack(
        (
            np.broadcast_to(a.max(-1, keepdims=True), a.shape),
            g,
            a + 0.5 * a.std(axis=1, keepdims=True) * g,
        ),
        axis=1,
    )
    h = study.minimum(a)
    for lock in [True, False]:
        cap = h if lock else np.full_like(h, np.inf)
        x = passes(a, cap, goals)
        if check:
            np.testing.assert_array_equal(x[:4], study.passes(a[:4], cap[:4], goals[:4]))
        if lock:
            assert np.array_equal(
                np.maximum(x, h[:, None, :, None]),
                np.broadcast_to(np.maximum(a, h[:, :, None])[:, None], x.shape),
            )
        # Verify the full empirical hourly law in each 28-member group.
        v = np.concatenate((a[:, None], x), axis=1)
        if check:
            np.testing.assert_array_equal(
                np.sort(v, axis=2), np.broadcast_to(np.sort(a, axis=1)[:, None], v.shape)
            )
        s = study.targets(v)
        if lock:
            for k in [0, 2]:
                b = s[:, k]
                np.testing.assert_allclose(
                    b, np.broadcast_to(b[:, :1], b.shape), rtol=0.0, atol=1.0e-9
                )
                b[:] = b[:, :1]
        yield np.sort(
            s.reshape(n, groups, 3, 8, 28).transpose(0, 2, 3, 1, 4).reshape(n, 3, 8, m), axis=-1
        )


def run(args, t):
    sys.path.insert(0, str(args.replication.resolve()))
    sys.path.insert(0, str(args.cap.resolve()))
    import study

    def load(part):
        src, d = inputs(args, t, part)
        d.setdefault("cluster", d["series"])
        x = np.load(args.paths / f"{t}_{part}_pathfm.npy", mmap_mode="r")
        f = args.work / f"{t}_{part}_features.npy"
        if not f.exists():
            vals = [[], []]
            for i in range(0, len(x), 24):
                a = (
                    np.maximum(0.0, x[i : i + 24].astype(float))
                    / src["context"][i : i + 24].mean(1)[:, None, None]
                )
                for j, v in enumerate(
                    generate(a, (413 if part == "train" else 1709) + i, study, i == 0)
                ):
                    vals[j].append(v)
            np.save(f, np.stack([np.concatenate(v) for v in vals]))
        return d, np.load(f, mmap_mode="r")

    begin = time.monotonic()
    tr, arr = load("train")
    m = study.mass(tr)
    obs = study.targets(tr["y"])
    matrices = np.array(
        [
            [
                np.einsum("n,njk->jk", m, study.gram(np.ascontiguousarray(v[:, k]), obs[:, k]))
                for k in [0, 1]
            ]
            for v in arr
        ]
    )
    q = matrices / matrices[0, :, 0, 0][None, :, None, None]
    identity = np.eye(8)
    w = {
        "initial": (0, identity[0]),
        "twice": (0, identity[2]),
        "eight": (0, identity[4]),
        "constrained": (0, study.solve(q[0, 1])),
        "unrestricted": (1, study.solve(q[1, 1])),
        "joint": (1, study.solve(q[1].mean(axis=0))),
        "joined": (0, study.solve(q[0].mean(axis=0))),
    }
    pd.DataFrame({s: x for s, (_, x) in w.items()}, index=study.UPDATES).to_csv(
        args.output / (t + "_weights.csv")
    )
    te, data = load("test")
    v = study.evaluate(te, data, w, t, args.output)
    np.savez(
        args.work / (t + "_scores.npz"),
        **{s + "_" + k: r for s, vs in v.items() for k, r in vs.items()},
    )
    if (args.paths / f"{t}_path_scores.npz").exists():
        raw = np.load(args.paths / f"{t}_path_scores.npz")
        for a, b in (("minimum", "limit"), ("peak", "peak"), ("ramp", "ramp")):
            np.testing.assert_allclose(raw["pathfm_" + a], v["initial"][b], atol=1.0e-8, rtol=0)
    print(t, "finished in", round(time.monotonic() - begin, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["replication", "inputs", "archives", "paths", "cap", "work", "output"]:
        p.add_argument(key, type=Path)
    p.add_argument(
        "--tasks", nargs="+", default=PUBLIC, choices=(*PUBLIC, "ontario", "brazil", "sites")
    )
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    args.work.mkdir(exist_ok=True, mode=0o700, parents=True)
    args.output.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for fut in [ex.submit(run, args, t) for t in args.tasks]:
            fut.result()

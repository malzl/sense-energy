"""Sensitivity to the roughness penalty and the number of coordinate sweeps."""

from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "preserved"))
from repair import (
    cached,
    mass,
    solve,
    configure,
    comparisons,
    targets,
    grams,
    step,
    laws,
    KEYS,
    KEY,
)
from budgeted import floor


def lap(x, h, power):
    # For p>2 the neighbour average does not encode the ordering of costs.
    # Solve exact assignments of the free readings. Scale each column to avoid underflow.
    z = x.copy()
    for parity in (0, 1):
        times = np.arange(parity, z.shape[-1], 2)
        for t in times:
            v = z[:, :, t]
            left = z[:, :, t - 1] if t > 0 else z[:, :, t + 1]
            right = z[:, :, t + 1] if t < z.shape[-1] - 1 else z[:, :, t - 1]
            d = np.abs(left[:, :, None] - v[:, None, :])
            e = np.abs(right[:, :, None] - v[:, None, :])
            scale = np.maximum(1.0e-10, np.maximum(d.max((1, 2)), e.max((1, 2))))
            cost = (d / scale[:, None, None]) ** power + (e / scale[:, None, None]) ** power
            cur = v >= h
            bad = (v[:, None, :] >= h[:, :, None]) | cur[:, :, None] | cur[:, None, :]
            ids = np.arange(v.shape[1])
            bad[:, ids, ids] = False
            cost[bad] = np.inf
            for i, a in enumerate(cost):
                ix, jx = linear_sum_assignment(a)
                z[i, :, t] = v[i, jx]
    return z


def calc(z, h, k, seed):
    b = list(laws(z, k, seed))
    s = b[4]
    for _ in range(3):
        s = step(s, h, 0.0, 2, z)
        b.append(s)
    for p in (4, 8):
        s = z
        for _ in range(2):
            s = lap(s, h, p)
            b.append(s)
    e = np.stack(b, axis=1)
    np.testing.assert_array_equal(np.sort(e, 2), np.broadcast_to(np.sort(z, 1)[:, None], e.shape))
    np.testing.assert_array_equal(
        np.maximum(e, h[:, None, :, None]),
        np.broadcast_to(np.maximum(z, h[:, :, None])[:, None], e.shape),
    )
    for p, ix in [(2, [0, 3, 4, 9, 10, 11]), (4, [0, 12, 13]), (8, [0, 14, 15])]:
        v = (abs(np.diff(e[:, ix], axis=-1)) ** p).sum((2, 3))
        assert np.all(v[:, 1:] <= v[:, :-1] + 1.0e-10 * (1.0 + v[:, :-1]))
    return e


def design(panel, train, kind):
    _, h, y = panel
    parts = []
    for lo in range(0, len(y), 96):
        sl = slice(lo, lo + 96)
        z = h[sl]
        k = 0.20 if kind == "box" else np.nextafter(z.max(-1) - floor(z, 0.4), np.inf)
        s = calc(z, z.max(-1) - k, k, lo + (413 if train else 1709))
        f = np.ascontiguousarray(targets(s).transpose(0, 3, 1, 2))
        f.sort(-1)
        parts.append(grams(f, targets(y[sl])))
    return np.concatenate(parts)


def fit(task, src, kind):
    tr, te = cached(task, src)
    m, m1 = mass(tr[0]), mass(te[0])
    Q = design(tr, True, kind)
    R = design(te, False, kind)
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    train = np.einsum("i,ihjk->hjk", m, Q / scale[None, :, None, None])
    a = train[1:].mean(0)
    names = list(KEY) + [
        "sweeps4",
        "sweeps6",
        "sweeps8",
        "fourth1",
        "fourth2",
        "eighth1",
        "eighth2",
    ]
    weights = {name: np.eye(len(a))[j] for j, name in enumerate(names)}
    for label, q, n in [
        ("original_fit", a, 9),
        ("extra_sweeps", a, 12),
        ("full_fit", a, 16),
        ("ramp_fit", train[2], 16),
    ]:
        w = solve(q[:n, :n])
        weights[label] = np.r_[w, np.zeros(len(a) - n)]
    out = {}
    details = []
    for name, p in weights.items():
        val = np.einsum("j,ihjk,k->ih", p, R, p)
        np.testing.assert_allclose(val[:, 0], R[:, 0, 0, 0], atol=1.0e-10, rtol=0.0)
        val[:, 0] = R[:, 0, 0, 0]
        out[name] = {metric: 100 * val[:, j] for j, metric in enumerate(KEYS)}
        details.append(
            dict(task=task, source=src, method=name, objective=p @ a @ p, **dict(zip(names, p)))
        )
    mapping = {
        "original": "history",
        "original_fit": "direct",
        "extra_sweeps": "fixed",
        "full_fit": "nested",
        "twice": "separate",
    }
    rev = {v: k for k, v in mapping.items()}
    tab = comparisons(task, te[0], {mapping.get(k, k): v for k, v in out.items()}, 14).replace(
        {"method": rev, "ref": rev}
    )
    tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"])
    tab.to_csv(ROOT / f"{task}_{src}_{kind}.csv", index=False)
    pd.DataFrame(details).to_csv(ROOT / f"{task}_{src}_{kind}_weights.csv", index=False)
    print(
        task,
        kind,
        "ramp CRPS",
        [
            round(m1 @ out[k]["ramp"], 4)
            for k in ("original", "original_fit", "extra_sweeps", "full_fit", "ramp_fit")
        ],
        flush=True,
    )


if __name__ == "__main__":
    configure()
    for task in sys.argv[3:]:
        fit(task, sys.argv[2], sys.argv[1])

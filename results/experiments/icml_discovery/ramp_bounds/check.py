"""Necessary CDF inequalities for jointly reporting peaks, time marginals and a scalar ramp."""

from pathlib import Path
import numpy as np
import numba as nb
from scipy.optimize import linear_sum_assignment
import itertools, os, sys
import pandas as pd

ROOT = Path(__file__).parent.resolve()
CACHE = Path(os.environ["RUN_CACHE"])
TASKS = [
    "proenfo_gfc12",
    "proenfo_gfc14",
    "proenfo_gfc17",
    "ercot_1H",
    "entsoe_1H",
    "neso",
    "europe",
]


@nb.njit
def costs(x, floor):
    """Minimum bottleneck for each (date, envelope, observed marginal atom).

    Remove mandatory atoms from the free pool up to a roundoff buffer.
    Each duplicate retains its original column index. A mandatory row
    receives its own copy, which entails no loss as equal atoms can be relabelled.
    """
    t, n = x.shape
    out = np.full((t, n, n), np.inf)
    for h in range(n):
        for i in range(t):
            out[i, h, h] = 0.0
            if x[i, h] <= floor[h] + 1.0e-11:
                for j in range(n):
                    if x[i, j] <= min(floor[h], floor[j]) + 1.0e-11:
                        out[i, h, j] = 0.0
    # Forward and backward bottleneck recursions, with time in the first axis.
    for sign in (1, -1):
        for h in range(n):
            dp = np.empty(n)
            buf = np.empty(n)
            for j in range(n):
                dp[j] = 0.0 if np.isfinite(out[0 if sign == 1 else t - 1, h, j]) else np.inf
            for z in range(1, t):
                i = z if sign == 1 else t - 1 - z
                for j in range(n):
                    v = np.inf
                    if np.isfinite(out[i, h, j]):
                        for k in range(n):
                            if dp[k] < v:
                                v = min(v, max(dp[k], abs(x[i, j] - x[i - sign, k])))
                    buf[j] = v
                    out[i, h, j] = max(v, out[i, h, j])
                dp, buf = buf, dp
    return out


@nb.njit
def cardinality(d, r, stop):
    # Augment a bipartite matching. Early return once size cannot tighten the bound.
    n = len(d)
    m = np.full(n, -1, np.int64)
    size = 0
    q = np.empty(n, np.int64)
    parent = np.empty(n, np.int64)
    via = np.empty(n, np.int64)
    for i in range(n):
        for j in range(n):
            parent[j] = -1
            via[j] = -1
        q[0] = i
        length = 1
        pos = 0
        found = False
        while pos < length and not found:
            h = q[pos]
            pos += 1
            for j in range(n):
                if d[h, j] <= r and parent[j] < 0:
                    parent[j] = h
                    if m[j] < 0:
                        l = j
                        while l >= 0:
                            a = parent[l]
                            m[l] = a
                            l = via[a]
                        found = True
                        break
                    via[m[j]] = j
                    q[length] = m[j]
                    length += 1
        if found:
            size += 1
        if size >= stop:
            return size
    return size


@nb.njit
def certificate(d, cheap, r):
    t, n, _ = d.shape
    base = (cheap <= r).sum()
    reach = 0
    for h in range(n):
        if d[0, h].min() <= r:
            reach += 1
    cap = reach
    for i in range(t):
        # The diagonal gives a feasible matching of at least count entries.
        count = 0
        for h in range(n):
            if d[i, h, h] <= r:
                count += 1
        if count < cap:
            cap = min(cap, cardinality(d[i], r, cap))
            if cap == 0:
                break
    return base / n, reach / n, cap / n


@nb.njit
def bounds(x, floor, rr):
    d = costs(x, floor)
    z = np.maximum(x, floor)
    cheap = np.zeros(len(floor))
    for k in range(1, len(x)):
        cheap = np.maximum(cheap, np.abs(z[k] - z[k - 1]))
    a = np.empty((len(rr), 3))
    for i, r in enumerate(rr):
        a[i] = certificate(d, cheap, r + 1.0e-10)
    return a


def numerical():
    rng = np.random.default_rng(413)
    for i in range(300):
        n = 1 + i % 28
        x = rng.random((n, n))
        r = rng.random()
        match = x <= r
        ii, jj = linear_sum_assignment(~match)
        assert match[ii, jj].sum() == cardinality(x, r, n)
    for i in range(80):
        a = rng.integers(0, 6, (5, 3)).astype(float)
        f = np.maximum(0.0, a.max(0) - rng.integers(1, 5))
        v = costs(a, f)
        for h in range(3):
            y = np.full((5, 3), np.inf)
            feasible = [
                ([h] if u[h] > f[h] else np.flatnonzero(u <= np.minimum(f, f[h]))) for u in a
            ]
            for j in itertools.product(*feasible):
                ind = np.arange(5), np.array(j)
                y[ind] = np.minimum(y[ind], np.max(abs(np.diff(a[ind]))))
            np.testing.assert_array_equal(v[:, h], y)
        r = np.arange(6, dtype=float)
        q = bounds(a, f, r)
        observed = np.abs(np.diff(a, axis=0)).max(0)
        assert (q[:, 2] + 1.0e-10 >= (observed[None, :] <= r[:, None]).mean(-1)).all()
    print("300 matching tests, 80 exhaustive path tests passed", flush=True)


def study(task, source="chronos"):
    meta = pd.read_csv(CACHE / f"{source}_{task}_test_meta.csv")
    h = np.load(CACHE / f"{source}_{task}_test_x.npz")["h"]
    with np.load(CACHE / f"{task}_scalar_cdf.npz") as data:
        x, p = data["x"], data["p"]
    assert (
        x.shape == p.shape == h.shape[:2] and np.all(p >= 0.0) and np.all(np.diff(x, axis=1) >= 0)
    )
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1.0e-10, rtol=0.0)
    h = np.ascontiguousarray(h.transpose(0, 2, 1))
    w = (1.0 / meta.groupby("j").j.transform("count") / meta.j.nunique()).to_numpy()
    a = np.sort(h, axis=1)[:, ::-1]
    capped = np.maximum(0.0, h.max(1) - 0.2)
    energy = 0.8 if h.shape[1] == 48 else 0.4
    budget = np.maximum(
        capped,
        ((np.cumsum(a, axis=1) - energy) / np.arange(1, h.shape[1] + 1)[None, :, None]).max(1),
    )
    cdf = np.cumsum(p, axis=1)
    records = []
    for label, f in [("budget", budget), ("power", capped)]:
        row = []
        for i, z in enumerate(h):
            original = np.abs(np.diff(z, axis=0)).max(0)
            tol = np.array([0.0, 0.0025, 0.005, 0.01])
            rr = np.r_[(x[i, None, :] + tol[:, None]).ravel(), original]
            b = bounds(z, f[i], rr)
            q = b[: -len(original)].reshape(len(tol), len(original), 3)
            assert np.all(q[:, :, 0] + 1.0e-8 >= q[:, :, 1]) and np.all(
                q[:, :, 1] + 1.0e-8 >= q[:, :, 2]
            )
            # Both original and proposed trajectories must satisfy the inequalities.
            check = (original[None, :] <= rr[:, None]).mean(-1)
            assert np.max(check[:, None] - b) < 1.0e-8
            deficit = (cdf[i, None, :, None] - q).max(1).clip(0, 1)
            row.append(deficit)
        d = np.stack(row)
        np.save(CACHE / f"bound_{task}_{label}.npy", d)
        for j, t in enumerate(tol):
            for k, kind in enumerate(("peak_only", "paths", "matching")):
                v = d[:, j, k]
                records.append(
                    dict(
                        task=task,
                        limit=label,
                        slack_points=t * 100,
                        bound=kind,
                        origins=len(h),
                        series=meta.j.nunique(),
                        mean_gap=100 * w @ v,
                        observed_max=100 * np.max(v),
                        infeasible=(v > 1.0e-7).sum(),
                        incompatible_share=100 * w @ (v > 1.0e-7),
                        at_least_5pp=100 * w @ (v > 0.05 - 1.0e-7),
                        at_least_10pp=100 * w @ (v > 0.10 - 1.0e-7),
                    )
                )
        print(
            task,
            label,
            [
                (r["infeasible"], round(r["mean_gap"], 2), round(r["at_least_5pp"], 2))
                for r in records[-12:]
                if r["bound"] == "matching"
            ],
            flush=True,
        )
    pd.DataFrame(records).to_csv(ROOT / f"{task}_bounds.csv", index=False)


if __name__ == "__main__":
    numerical()
    for task in sys.argv[1:] or TASKS:
        study(task)

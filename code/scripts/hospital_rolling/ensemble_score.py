"""Form the equal-member mixture, keep all native quantiles and score on the host."""

import os, sys, time, fcntl
from functools import lru_cache
import numpy as np
from numba import njit
from ensemble_source import WX
from grid import HALF, load, save
from ensemble_paths import VISITS
from cadence_scores import _values, path_for, atomic
from forecast_store import encode, decode


@njit(cache=True, nogil=True)
def mixture(rows, p):
    # Generalised inverse of the mixture of piecewise-linear quantile functions.
    # A flat portion (also either constant tail) contributes an atom.
    n, m, k = rows.shape
    out = np.empty((n, k), np.float32)
    for i in range(n):
        xx = rows[i].astype(np.float64).ravel()
        ix = np.argsort(xx)
        last = xx[ix[0]]
        slope = 0.0
        prob = 0.0
        goal = 0
        for j in ix:
            loc = xx[j]
            level = j % k
            nextprob = prob + (loc - last) * slope
            while goal < k and m * p[goal] <= nextprob and slope > 0:
                out[i, goal] = min(loc, max(last, last + (m * p[goal] - prob) / slope))
                goal += 1
            if level == 0:
                nextprob += p[0]
            elif loc > xx[j - 1]:
                slope -= (p[level] - p[level - 1]) / (loc - xx[j - 1])
            if level == k - 1:
                nextprob += 1.0 - p[-1]
            elif xx[j + 1] == loc:
                nextprob += p[level + 1] - p[level]
            else:
                slope += (p[level + 1] - p[level]) / (xx[j + 1] - loc)
            while goal < k and m * p[goal] <= nextprob + 1e-10:
                out[i, goal] = loc
                goal += 1
            prob = nextprob
            last = loc
        if goal != k or abs(prob - m) > 1e-4:
            raise ValueError("CDF integration error")
    return out


def pool(q, p):
    rows = np.ascontiguousarray(q.reshape(q.shape[0], -1, len(p)).transpose(1, 0, 2))
    ans = mixture(rows, p).reshape(q.shape[1:])
    assert (np.diff(ans, axis=-1) >= 0).all() and np.isfinite(ans).all()
    return ans


@lru_cache(None)
def panel(visit):
    return load("visit" if visit else "main")


def evaluate(a, u, q, p):
    stop = min(q.shape[1], 336)
    idx = u + np.arange(stop)
    start, end = a["split"][-2:]
    t = np.minimum(end - 1, idx)
    valid = (idx >= start) & (idx < end) & (a["clock"][t] == a["clock"][u - 1])
    assert np.all(a["utc"][t[valid]] == a["utc"][u] + (idx[valid] - u) * HALF)
    obs = np.where(valid[:, None] & a["ok"][u], a["y"][t], np.nan) / a["scale"]
    norm = (q[:, :stop] / a["scale"][:, None, None]).astype("f")
    score, error, width, covered, ranks = _values(obs.T, norm, p)
    return dict(crps=score, residual=error, width80=width, covered=covered, rank=ranks)


def store(folder, key, a, b, off, q, p, daily=None):
    u = b + off
    stats = evaluate(a, u, q, p)
    h = stats["crps"].shape[1]
    baseline = path_for(key, b, off)
    if baseline.is_file():
        with np.load(baseline) as z:
            np.testing.assert_array_equal(a["split"], z["split"])
            np.testing.assert_array_equal(np.isfinite(stats["crps"]), np.isfinite(z["crps"][:, :h]))
            stats["original_crps"] = z["crps"][:, :h]
            stats["original_residual"] = z["residual"][:, :h]
    arrays = {}
    for name, value in [("profile", q), ("daily", daily)]:
        if value is None:
            continue
        value = np.ascontiguousarray(value, dtype="f")
        buf = encode(value)
        assert np.array_equal(decode(buf, value.shape), value)
        arrays[name] = buf
        arrays[name + "_shape"] = np.asarray(value.shape)
    save(folder / "distribution.npz", p=p, origin=u, **arrays)
    atomic(folder / "scores.npz", p=p, origin=u, split=a["split"], **stats)
    print(folder.relative_to(WX), h, "scored", np.isfinite(stats["crps"]).sum(), flush=True)


def finish(folder):
    key, source, offset, anchor = folder.relative_to(WX / "demand").parts
    a = panel(key in VISITS)
    with np.load(folder / "ready.npz") as z:
        np.testing.assert_array_equal(a["split"], z["split"])
        n, m, p, u, h = int(z["n"]), int(z["m"]), z["p"], int(z["origin"]), int(z["horizon"])
    assert n == len(a["scale"]) and u == int(anchor) + int(offset)
    parts = [folder / f"m{i:02d}.npz" for i in range(n)]
    if not (folder / "scores.npz").exists():
        q = []
        daily = []
        for path in parts:
            with np.load(path) as chunk:
                assert chunk["origin"] == u
                np.testing.assert_array_equal(chunk["p"], p)
                x = chunk["q"]
                assert x.shape == (m, h, len(p))
                q.append(pool(x, p))
                if "daily" in chunk:
                    valid = max(0, min(7, (h - ((-u) % 48)) // 48))
                    if valid:
                        daily.append(pool(chunk["daily"][:, :valid], p))
        store(
            folder,
            key,
            a,
            int(anchor),
            int(offset),
            np.array(q),
            p,
            np.array(daily) if daily else None,
        )
    if not (folder / "distribution.npz").exists():
        raise RuntimeError("missing profile")
    # Only the temporary member-level tensors of this completed issue are released.
    for path in parts:
        path.unlink(missing_ok=True)
    (folder / "ready.npz").unlink()


def watch():
    while True:
        for path in sorted((WX / "demand").glob("*/*/*/*/ready.npz")):
            with (path.parent / "lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if path.exists():
                    finish(path.parent)
        time.sleep(10)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "watch":
        watch()
    elif sys.argv[1] == "check":
        from grid import P

        for m in (1, 4, 51):
            x = np.repeat(np.maximum(0, (P - 0.3) * 2)[None, None, :], m, axis=0).astype("f")
            np.testing.assert_allclose(pool(x, P), x[0], atol=1e-6)
        np.testing.assert_allclose(
            pool(np.broadcast_to(np.arange(4, dtype="f")[:, None, None], (4, 1, len(P))), P),
            np.ceil(4 * P[None, :]) - 1,
        )
        print("mixture checks passed")

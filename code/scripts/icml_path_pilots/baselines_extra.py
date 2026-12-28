"""Pilot AR fit and a 32-member trajectory shuffle using historical PITs."""

import argparse
import hashlib
import os
import time

import numpy as np
from baselines import _linear, _ranked, paths
from baselines_full import chunks
from panel import CACHE, RESULT, eligible, inputs, sources

DEST = RESULT / "implied"


def save(path, values):
    assert values.dtype == np.float32 and values.shape[1] == 32 and np.isfinite(values).all()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.partial.npy")
    np.save(tmp, values)
    tmp.replace(path)


def pilot(source):
    d = inputs(source)
    with np.load(RESULT / "base" / f"{source}.npz") as f:
        np.testing.assert_array_equal(f["ids"], d["ids"])
        q, a, masks, levels, al = (f[k] for k in ("q", "agg", "masks", "levels", "agg_levels"))
    seed = int.from_bytes(hashlib.sha256(source.encode()).digest()[:4], "little")
    arr = np.empty((len(q), 32, q.shape[1]), np.float32)
    for i in range(0, len(q), 64):
        s = slice(i, i + 64)
        arr[s] = paths(
            d["ctx"][s],
            q[s],
            None,
            levels,
            a[s],
            masks,
            al,
            n=32,
            seed=[729, seed, i],
            methods=["implied_ar"],
        )["implied_ar"]
    with np.load(RESULT / "controls/base" / f"{source}.npz") as f:
        np.testing.assert_array_equal(np.sort(f["baron_rank"], 1), np.sort(arr, 1))
    save(DEST / "base" / f"{source}.npy", arr)


def pit(q, levels, y):
    """Linear interpolation of the PIT, with the rightmost knot at a plateau."""
    z = np.sort(q.astype(float), axis=-1)
    i = (z <= y[..., None]).sum(2) - 1
    j = np.clip(i, 0, len(levels) - 2)
    lo = np.take_along_axis(z, j[..., None], 2)[..., 0]
    hi = np.take_along_axis(z, j[..., None] + 1, 2)[..., 0]
    w = np.divide(y - lo, hi - lo, out=np.zeros_like(lo), where=hi > lo)
    u = levels[j] + w * (levels[j + 1] - levels[j])
    return np.where(i < 0, levels[0], np.where(i >= len(levels) - 1, levels[-1], u))


def shuffle():
    c, y, ids, history = eligible(all_cases=True)
    # Donors all end at or before issue, including the last half-hour.
    assert (c["first"].to_numpy()[history] + 47 <= c["last"].to_numpy()[ids, None]).all()
    levels = np.load(CACHE / "levels.npy")
    all_q = np.empty((len(c), 48, len(levels)), np.float32)
    for path, sel, idx in chunks(np.arange(len(c))):
        with np.load(path) as f:
            all_q[sel] = f["q"][idx]
    u = np.full(y.shape, np.nan)
    donors = np.unique(history)
    for i in range(0, len(donors), 512):
        k = donors[i : i + 512]
        u[k] = pit(all_q[k], levels, y[k])
    assert np.isfinite(u[donors]).all()
    rng = np.random.default_rng([729, 64, 32])
    # Sampling without replacement selects the same whole days at all 48 steps.
    selected = np.take_along_axis(history, rng.random(history.shape).argsort(1)[:, :32], axis=1)
    assert (np.diff(np.sort(selected, axis=1), axis=1) > 0).all()
    noise = rng.random((*selected.shape, 48), dtype=np.float32) * 1e-6
    grid = (np.arange(32) + 0.5) / 32
    for source in ["sense", "sense_full"]:
        if source == "sense":
            with np.load(RESULT / "base/sense.npz") as f:
                pos = ids.searchsorted(f["ids"])
                np.testing.assert_array_equal(ids[pos], f["ids"])
                np.testing.assert_array_equal(levels, f["levels"])
                q = f["q"]
        else:
            pos = np.arange(len(ids))
            q = all_q[ids]
        arr = np.empty((len(pos), 32, 48), dtype=np.float32)
        for i in range(0, len(pos), 256):
            s = slice(i, i + 256)
            step_values = _linear(np.sort(q[s], axis=-1), levels, grid, clamp=True)
            scores = u[selected[pos[s]]] + noise[pos[s]]
            arr[s] = _ranked(step_values, scores)
            np.testing.assert_array_equal(
                np.sort(arr[s], 1), step_values.transpose(0, 2, 1).astype(np.float32)
            )
        save(DEST / "shuffle" / f"{source}.npy", arr)
        print("shuffle", source, len(arr), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "shuffle"])
    args = parser.parse_args()
    os.umask(0o077)
    start = time.monotonic()
    if args.mode == "pilot":
        for key in sources():
            pilot(key)
            print(key, round(time.monotonic() - start, 1), flush=True)
    else:
        shuffle()


if __name__ == "__main__":
    main()

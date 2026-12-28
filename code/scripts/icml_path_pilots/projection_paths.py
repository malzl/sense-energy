"""Generate private path arrays for the common pilot case lists."""

import argparse
import hashlib
import os
import time

import numpy as np
import pandas as pd
from projection import project, sample_paths, score
from projection_report import DEST, EXP, METRICS, PILOT


def rank_restore(key):
    """Keep the ranks of the incremental coupling and restore the original quantile grid."""
    from baselines import _linear

    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")
    rng = np.random.default_rng([729, seed, 53])
    with np.load(PILOT / "base" / (key + ".npz")) as z:
        q, levels = z["q"], z["levels"]
    paths = np.load(DEST / (key + "_increment.npy"), mmap_mode="r")
    assert paths.shape == (len(q), 32, q.shape[1])
    out = np.empty(paths.shape, dtype=np.float32)
    for lo in range(0, len(q), 256):
        sl = slice(lo, lo + 256)
        p = paths[sl]
        idx = np.lexsort((rng.random(p.shape), p), axis=1).argsort(1)
        strat = (
            _linear(np.sort(q[sl], axis=-1), levels, (np.arange(32) + 0.5) / 32, clamp=True)
            .swapaxes(1, 2)
            .astype(np.float32)
        )
        out[sl] = np.take_along_axis(strat, idx, axis=1)
        np.testing.assert_array_equal(np.sort(out[sl], axis=1), strat)
    dest = DEST / (key + "_rank.npy")
    temp = dest.with_suffix(".partial.npy")
    np.save(temp, out)
    temp.replace(dest)
    print("Ranks restored", key, out.shape, flush=True)


def run(key, path, bins):
    with np.load(path) as z:
        q, ag, masks, inc, y, se, window, levels, al, ids = [
            z[k]
            for k in (
                "q",
                "agg",
                "masks",
                "inc",
                "y",
                "se",
                "window",
                "levels",
                "agg_levels",
                "ids",
            )
        ]
    if key not in {"sense", "synthetic"}:
        p = pd.read_csv(EXP / "icml_scout/public/scores_base" / (key + ".csv"), usecols=["item"])
        assert np.array_equal(np.unique(p.item), ids)
    b, h = y.shape
    ix = np.flatnonzero((masks.sum(1) == 2) & (masks[:, 1:] & masks[:, :-1]).any(1))
    ix = ix[masks[ix].argmax(1).argsort()]
    assert len(ix) == h - 1
    names = ["", "_increment"]
    output = {n: np.empty((b, 32, h), np.float32) for n in names}
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")
    stats = []
    for lo in range(0, b, 64):
        sl = slice(lo, lo + 64)
        res = project(
            np.sort(q[sl], axis=-1),
            np.sort(ag[sl][:, ix], axis=-1),
            masks[ix],
            levels,
            al,
            bins=bins,
        )
        for k in names:
            kw = {} if not k else dict(inc_q=inc[sl][:, ix], inc_levels=al)
            output[k][sl] = sample_paths(res, seed=[729, seed, lo], **kw)
        loss = {k: v / se[sl] for k, v in score(res, y[sl]).items()}
        loss["violation"] = res["violation"]
        loss["gap"] = res["info"][:, 1] / np.maximum(res["info"][:, 0], 1e-12)
        stats.append(pd.DataFrame(loss))
    f = pd.concat(stats, ignore_index=True)
    for name in names:
        assert np.isfinite(output[name]).all()
        dest = DEST / (key + name + ".npy")
        temp = dest.with_suffix(".partial.npy")
        np.save(temp, output[name])
        temp.replace(dest)
    if key == "sense":
        return []
    mean = f.groupby(window).mean().mean()
    out = []
    for m in METRICS:
        raw = mean[m + "_raw"]
        fit = mean[m + "_fit"]
        out.append(
            dict(
                task=key,
                cases=b,
                bins=bins,
                metric=m,
                raw=raw,
                fit=fit,
                gain=100 * (1 - fit / raw) if raw > 0 else np.nan,
                certificate=mean.certificate if m == "combined" else np.nan,
                gap_max=f.gap.max(),
                violation=f.violation.max(),
            )
        )
    return out


if __name__ == "__main__":
    os.umask(0o077)
    DEST.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", nargs="+", choices=["sense", "sense_full"])
    parser.add_argument("--synthetic", action="store_true")
    options = parser.parse_args()
    if options.restore:
        for key in options.restore:
            rank_restore(key)
    if options.synthetic:
        path = PILOT / "base/synthetic.npz"
        started = time.monotonic()
        while not path.exists() and time.monotonic() - started < 900:
            time.sleep(2)
        data = pd.DataFrame(run("synthetic", path, 32))
        data.to_csv(DEST / "simulated_32.csv", index=False)
        print(data.to_string(index=False), flush=True)
    if options.restore or options.synthetic:
        raise SystemExit
    keys = ["sense"] + sorted(z.stem for z in (EXP / "icml_scout/public/scores_base").glob("*.csv"))
    t = time.monotonic()
    rows = []
    for key in keys:
        src = PILOT / "base" / (key + ".npz")
        while not src.exists() and time.monotonic() - t < 900:
            time.sleep(2)
        rows += run(key, src, 32)
        print(key, round(time.monotonic() - t, 1), flush=True)
    df = pd.DataFrame(rows)
    assert df.task.nunique() == 31 and df.cases.sum() == 4 * 7075
    df.to_csv(DEST / "public_32.csv", index=False)
    print(df.groupby("metric").gain.agg(["count", "median", "mean"]), flush=True)

"""Generate private Markov ensembles from complete, timing-corrected records."""

import argparse
import hashlib
import os
import time

import numpy as np
from panel import CACHE, eligible
from projection import project, sample_paths
from projection_report import DEST, PILOT


def save(x, tag):
    assert x.shape == (18535, 32, 48) and np.isfinite(x).all()
    out = DEST / ("sense_full" + tag + ".npy")
    temp = out.with_suffix(".partial.npy")
    np.save(temp, x)
    temp.replace(out)


def main(wait):
    os.umask(0o077)
    DEST.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    c, _, ids, _ = eligible(all_cases=True)
    seed = int.from_bytes(hashlib.sha256(b"sense_full").digest()[:4], "little")
    masks = np.load(CACHE / "masks.npy")[:47]
    lev = np.load(CACHE / "levels.npy")
    al = np.load(CACHE / "agg_levels.npy")
    output = np.empty((len(ids), 32, 48), np.float32)
    store = []
    low = 0
    offset = 0
    for part in sorted(CACHE.glob("part_*.npz")):
        assert int(part.stem.split("_")[-1]) == offset
        with np.load(part) as block:
            q = block["q"]
            hi = np.searchsorted(ids, offset + len(q))
            idx = ids[low:hi] - offset
            if len(idx):
                a = block["agg"][idx, :47]
                loc = project(q[idx], a, masks, lev, al, bins=32)
                result = {"fit": loc["fit"], "grid": loc["grid"]}
                output[low:hi] = sample_paths(result, n=32, seed=[729, seed, int(low)])
                store.append((low, hi, result))
                del loc
                print(hi, round(time.monotonic() - t, 1), flush=True)
            low = hi
            offset += len(q)
    assert low == len(ids) and offset == len(c)
    save(output, "")
    print("plain ready", round(time.monotonic() - t, 1), flush=True)
    src = PILOT / "base/sense_full.npz"
    t2 = time.monotonic()
    while not src.exists() and time.monotonic() - t2 < wait:
        time.sleep(2)
    with np.load(src) as f:
        assert np.array_equal(f["ids"], ids)
        inclev = f["agg_levels"]
        inc = f["inc"]
    assert inc.shape == (len(ids), 47, len(inclev)) and np.isfinite(inc).all()
    for lo, hi, result in store:
        output[lo:hi] = sample_paths(
            result, n=32, seed=[729, seed, int(lo)], inc_q=inc[lo:hi], inc_levels=inclev
        )
    save(output, "_increment")
    print("increment ready", round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait", type=int, default=0)
    main(p.parse_args().wait)

"""Cross distribution corrections with unchanged copula templates for the next local date."""

import argparse
import os

import numpy as np
from demand_copulas import run
from isotonic_demand import GRID, METHODS, contribution, corrections, observation, update
from isotonic_source import PRIVATE, inputs, read
from numba import njit


@njit(cache=True)
def compose(q, u, maps, out):
    for i in range(len(q)):
        for h in range(out.shape[1]):
            x = q[i, h]
            for k, idx in enumerate(maps[i, h // 48, ((u + h) % 48) // 12]):
                lo = int(idx)
                out[i, h, k] = x[lo] + (idx - lo) * (x[min(lo + 1, len(x) - 1)] - x[lo])


def cross(key, offset=0, source=None, variants=("iso_pool", "iso_clock")):
    variants = [k for k in variants if not (PRIVATE / k / f"{key}_{offset:02d}_0.npz").exists()]
    if not variants:
        return
    a, p, _ = inputs(key, offset)
    origins = a["anchors"] + offset
    q = read(key, offset, a, p) if source is None else source
    tr, te = a["split"][:2]
    threshold = np.nanquantile(a["y"][tr:te], 0.95, axis=0) / a["scale"]
    # Only the first two lead days can intersect the next midnight-to-midnight window.
    total = np.zeros((len(threshold), 7, 4, 2, len(p)))
    counts = np.zeros((7, 2, len(GRID)))
    days, freq = [], []
    left, right = [0] * 7, [0] * 7
    variants_out = {v: np.empty((*q.shape[:2], 96, len(p)), np.float32) for v in variants}
    with np.load(PRIVATE / "isotonic" / f"{key}_{offset:02d}.npz") as f:
        support = f["support"]
    for k, u in enumerate(origins):
        update(total, counts, days, freq, origins, k, left, right)
        np.testing.assert_array_equal(support[k], counts[:, 0].sum(1))
        maps = corrections(total, p)
        for v in variants:
            compose(q[k], u, maps[METHODS.index(v)], variants_out[v][k])
        delta, hits, _ = contribution(q[k], p, observation(a, u), threshold, u % 48, counts)
        days.append(delta)
        freq.append(hits)
    for v, z in variants_out.items():
        run(key, offset, 0, q, version=v, adjusted=z)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key")
    parser.add_argument("--offset", type=int, default=0)
    cross(**vars(parser.parse_args()))

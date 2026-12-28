"""Balanced starting times. Change time at every epoch or use the early time only."""

import numpy as np


def origins(ids, seed, arm):
    n = len(ids) // 64
    ix = ids[ids >= 0].reshape(64, -1)[0]
    sorted_ids = np.sort(ix)
    assert np.array_equal(
        np.sort(ids[ids >= 0].reshape(64, -1), 1), np.broadcast_to(sorted_ids, (64, len(ix)))
    )
    assign = np.zeros(sorted_ids[-1] + 1, dtype=np.int64)
    assign[np.random.default_rng([51043, seed]).permutation(ix)[: len(ix) // 2]] = 15
    z = assign[ids.clip(min=0)]
    if arm == "fixed":
        return np.full_like(ids, 15)
    if arm == "alternate":
        z = z.reshape(64, n, -1)
        z[1::2] = 15 - z[1::2]
        return z.reshape(ids.shape)
    raise ValueError(arm)

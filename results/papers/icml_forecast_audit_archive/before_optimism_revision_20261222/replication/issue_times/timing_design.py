"""Construct four forecasts on each date, with balanced or early assignments."""

import numpy as np

BLOCKS = {"sense": 403, "uci": 480}
SLOTS = np.array([0, 1, 7, 15])
TIMES = ("16:30", "17:00", "20:00", "00:00")
MODES = ("issue_lead", "target_clock", "target_lead", "issue_clock")
EARLY_MODES = MODES[:2]
STEPS = (1, 4, 16)
SEEDS = (0, 1, 2)


def assign(n, seed):
    assert n % 4 == 0
    z = np.random.default_rng([4326, seed]).random((n // 4, 4)).argsort(axis=1)
    blocks = np.random.default_rng([2137, seed]).permutation(n // 4) % 4
    return z.ravel(), np.repeat(blocks, 4)


def reassign(n, seed):
    assigned, fold = assign(n, seed)
    blocks = fold[::4]
    # Preserve the original four-way allocations in 40% of blocks, stratified by fold.
    rng = np.random.default_rng([2195, seed])
    for h in range(4):
        pos = rng.permutation(np.flatnonzero(blocks == h))
        assigned.reshape(-1, 4)[pos[: round(0.6 * len(pos))], :] = 0
    assert np.max(abs(np.bincount(assigned) / len(assigned) - [0.7, 0.1, 0.1, 0.1])) < 0.005
    return assigned, fold


def layout(x, mode):
    # Keep every available observation and mark missing slots explicitly.
    # All rows forecast precisely the 48 values at positions 351 through 398.
    assert x.shape[1] == 399 and mode in MODES
    align, output = mode.split("_")
    arr = np.full((len(x), 4, 351), np.nan, dtype="f")
    for k, t in enumerate(SLOTS):
        left = 0 if align == "target" else 15 - t
        arr[:, k, left : left + 336 + t] = x[:, : 336 + t]
    shifts = 15 - SLOTS if output == "lead" else np.zeros(4, dtype=int)
    return arr, shifts

"""Reproducible sample of matched forecast origins."""

import numpy as np


def choose(sub):
    # Twenty equal-count strata per site in chronological order. Within each stratum
    # select one case using a fixed seed, without looking at outcomes.
    rng = np.random.default_rng(413)
    out = []
    for j in range(77):
        frame = sub[sub.j == j].sort_values("day")
        assert len(frame) >= 20
        out.extend(rng.choice(part) for part in np.array_split(frame.index.to_numpy(), 20))
    return sub.loc[out].copy()

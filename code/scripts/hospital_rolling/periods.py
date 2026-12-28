"""Fixed evaluation populations. All bounds are local, end excluded.

Full history is descriptive for frozen forecasts only. Never change the
estimation scale or pass these expanded bounds into a fitted forecaster.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from grid import HALF, load


@lru_cache(maxsize=2)
def period_panel(visit=False):
    a = load("visit" if visit else "main")
    prior = a["anchors"].copy()
    a["test_split"] = a["split"].copy()
    if visit:
        avail = np.flatnonzero(np.isfinite(a["visits"]).any(1))
        start, stop = 48 * int(avail[0]), 48 * (1 + int(avail[-1]))
    else:
        start, stop = 0, len(a["wall"])
    a["split"][-2:] = [start, stop]
    # The first day with sufficient history can start part-way through a
    # 16:30-based cycle. Individual issue eligibility is assessed downstream.
    anchors = np.arange(max(start - 15, 33), stop - 47, 48, dtype=int)
    keep = a["clock"][anchors + 47] == a["clock"][anchors - 1]
    keep &= np.stack([a["ok"][anchors + d].any(1) for d in (0, 12, 24, 36)]).any(0)
    anchors = anchors[keep]
    assert np.isin(prior, anchors).all()
    assert np.all(anchors % 48 == 33)
    assert np.all(a["utc"][anchors + 47] - a["utc"][anchors] == 47 * HALF)
    a["anchors"] = anchors
    return a


if __name__ == "__main__":
    for visit in (False, True):
        panel = period_panel(visit)
        print("visits" if visit else "main", len(panel["anchors"]), "days")
        for split in ("test_split", "split"):
            start, end = panel[split][-2:]
            print(split, pd.Timestamp(panel["wall"][start]), pd.Timestamp(panel["wall"][end - 1]))

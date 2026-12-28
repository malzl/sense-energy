"""Score a method on the 399 daily test issues with the benchmark's own functions.

Every forecast passes through `score_fresh` (CRPS, error, coverage, width, ranks)
and the high-demand score of Table 1. The saved file holds sums by fortnight of
issue, site and lead day, plus CRPS by issue for the bank holiday comparison.
"""

import os
import sys

import numpy as np
from data import PRIVATE

from cadence_scores import score_fresh  # isort: skip
from grid import P  # isort: skip
from paper_high_demand import score  # isort: skip

CASES = 9_584_082
SCORES = PRIVATE / "scores"


def run(name, a, forecast, issues=None, save=True):
    """forecast(b) returns quantiles[site, lead, level] as shares of mean demand."""
    tr, te = a["split"][:2]
    threshold = np.nanquantile(a["y"][tr:te], 0.95, axis=0) / a["scale"]
    anchors = a["anchors"] if issues is None else a["anchors"][issues]
    block = (anchors - a["anchors"][0]) // (48 * 14)
    totals = np.zeros((29, 77, 7, 7))
    crps = np.empty((len(anchors), 77, 336), "f")
    ranks = np.zeros((336, len(P)), np.int64)
    start, stop = a["split"][-2:]
    for i, b in enumerate(anchors):
        q = np.asarray(forecast(int(b)), "f")[:, :336]
        # The scorer also fills seven calendar dates, unused here, from 15 further leads.
        s = score_fresh(a, int(b), np.concatenate([q, q[:, -1:].repeat(15, axis=1)], axis=1))
        t = np.arange(b, b + 336)
        ok = (t >= start) & (t < stop)
        t = t.clip(max=stop - 1)
        ok &= a["clock"][t] == a["clock"][b - 1]
        obs = np.where(ok[:, None] & a["ok"][b], a["y"][t], np.nan)
        obs /= a["scale"]  # in single precision, so that readings equal to the threshold agree
        np.testing.assert_array_equal(np.isfinite(obs.T), np.isfinite(s["crps"]))
        totals[block[i]] += score(obs.T, q, P, threshold, s["crps"])
        crps[i] = s["crps"]
        ranks += s["rank"]
    if issues is None:
        assert totals[..., 0].sum() == CASES
    if save:
        SCORES.mkdir(exist_ok=True, mode=0o700)
        tmp = SCORES / f"{name}.{os.getpid()}.part.npz"
        np.savez_compressed(tmp, totals=totals, crps=crps, rank=ranks, anchors=anchors)
        tmp.replace(SCORES / f"{name}.npz")
    return totals


def week(totals):
    """Site-average weekly CRPS, MAE, coverage, width and high-demand score."""
    x = totals.sum((0, 2))
    v = 100 * (x[:, 1:6] / x[:, :1]).mean(0)
    return dict(zip(["crps", "mae", "coverage80", "width80", "twcrps95"], v.round(4), strict=True))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        with np.load(SCORES / f"{name}.npz") as f:
            print(name, week(f["totals"]))

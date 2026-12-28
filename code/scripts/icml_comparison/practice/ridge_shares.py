"""Bias of the ridge regressions of ridge.py when a share of the dates is trained at 16:30 and the rest at midnight.

The expected bias comes from Proposition 1, the measured one from cross-fitting. Both are divided by the held-out squared
error at 16:30, as for the networks (shares.py). The dates at 16:30 are nested: a date trained there at 10% is also trained
there at 30%.

    python ridge_shares.py sense
"""

import sys

import numpy as np
import pandas as pd
from ridge import ORIGINS, OUT, folds, inputs, rows
from ridge_terms import EARLY, LATE, fit, optimism, terms

SHARES = (0, 10, 30, 50, 70, 90, 100)


def shared(share, n):
    """Weights, origins x dates: `share` percent of the dates have the whole weight at 16:30, the others at midnight."""
    first = np.random.default_rng(881209).permutation(n) < round(share * n / 100)
    w = np.zeros((len(ORIGINS), n))
    w[EARLY, first], w[LATE, ~first] = 1, 1
    return w, first


def main(src):
    x, _, day = rows(src)
    parts = [inputs(x, known, False, day % 7) for known in ORIGINS]
    a, y = np.stack([q[0] for q in parts]), parts[0][1]
    n, out = len(y), []
    for lam in (0.1, 1.0, 10.0):
        for share in SHARES:
            w, first = shared(share, n)
            for rep in range(4):
                f = folds(n, rep)
                dist, size, one = np.zeros(n), np.zeros(n), np.zeros(n)
                inside, held = np.zeros((2, n)), np.zeros((2, n))
                for k in range(5):
                    tr = f != k
                    g, mean, b = fit(a[:, tr], w[:, tr], y[tr], lam)
                    d, z = terms(a[:, tr], mean, g, EARLY, LATE)
                    dist[tr], size[tr] = dist[tr] + d / 4, size[tr] + z / 4
                    one[tr] += optimism(a[:, tr], mean, g, EARLY) / 4
                    for j, t in enumerate((EARLY, LATE)):
                        loss = ((y - a[t] @ b) ** 2).mean(1)
                        inside[j, tr] += loss[tr] / 4
                        held[j, ~tr] = loss[~tr]
                for name, m in (("all", np.ones(n, bool)), ("at_1630", first), ("at_midnight", ~first)):
                    if m.any() and (name == "all" or 0 < share < 100):
                        r = (held - inside)[:, m].mean(1)
                        out.append([src, lam, share, name, rep, m.sum(), dist[m].mean(), size[m].mean(), one[m].mean(), *r, held[0, m].mean()])
    d = pd.DataFrame(out, columns=["src", "lam", "share", "dates", "rep", "n", "distance", "size", "expected_early", "measured_early",
                                   "measured_late", "held_early"])
    d.to_csv(OUT / f"ridge_shares_{src}.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main(sys.argv[1])

"""The training mix without bias in a ridge regression (PROTOCOL.md, study R).

Every date is trained at 16:30 with weight w and at midnight with weight 1 - w. By Proposition 1 the expected optimism
of date i at input t is 2 s2 x_i(t)' G m_i with m_i = w x_i(s) + (1 - w) x_i(t), so the difference between the two
origins is 2 s2 (x_i(s) - x_i(t))' G m_i. For fixed G this is a line in w with the root

    w* = |B_t| / (B_s + |B_t|),

where B_s and B_t are the differences after training at s only and at t only. G moves with w. The script follows the
exact difference over a grid of w, in units of the noise variance, and compares its root with that of the line. It also
gives the difference measured by cross-fitting, in per cent of the held-out loss at 16:30 as the bias of the paper.

    python ridge_root.py            # both datasets, writes tables/ridge_root.csv
"""

import numpy as np
import pandas as pd
from ridge import ORIGINS, OUT, folds, inputs, rows
from ridge_terms import EARLY, LATE, fit, optimism

GRID = np.round(np.arange(0, 1.0001, 0.05), 2)


def mix(w, n):
    v = np.zeros((len(ORIGINS), n))
    v[EARLY], v[LATE] = w, 1 - w
    return v


def crossing(w, b):
    """The single root of a curve that changes sign once, by linear interpolation between grid points."""
    k = np.flatnonzero(np.sign(b[:-1]) != np.sign(b[1:]))
    assert len(k) == 1, k
    (k,) = k
    return w[k] - b[k] * (w[k + 1] - w[k]) / (b[k + 1] - b[k])


def main(src, lam=1.0):
    x, _, day = rows(src)
    parts = [inputs(x, known, False, day % 7) for known in ORIGINS]
    a, y = np.stack([q[0] for q in parts]), parts[0][1]
    n, out = len(y), []
    for w in GRID:
        v = mix(w, n)
        exp, ins, held = np.zeros(4), np.zeros((4, 2)), np.zeros((4, 2))
        for rep in range(4):
            f = folds(n, rep)
            inside, outside, diff = np.zeros((2, n)), np.zeros((2, n)), np.zeros(n)
            for k in range(5):
                tr = f != k
                g, mean, b = fit(a[:, tr], v[:, tr], y[tr], lam)
                diff[tr] += (optimism(a[:, tr], mean, g, EARLY) - optimism(a[:, tr], mean, g, LATE)) / 4
                for j, t in enumerate((EARLY, LATE)):
                    loss = ((y - a[t] @ b) ** 2).mean(1)
                    inside[j, tr] += loss[tr] / 4
                    outside[j, ~tr] = loss[~tr]
            exp[rep], ins[rep], held[rep] = diff.mean(), inside.mean(1), outside.mean(1)
        r = held.mean(0) - ins.mean(0)
        out.append(dict(src=src, lam=lam, w=w, expected=exp.mean(), measured_bias_pct=100 * (r[0] - r[1]) / held.mean(0)[0]))
    d = pd.DataFrame(out)
    for col in ("expected", "measured_bias_pct"):
        b = d[col].to_numpy()
        d[f"root_{col}"] = crossing(GRID, b)
        d[f"line_{col}"] = abs(b[0]) / (b[-1] + abs(b[0]))  # b[0]: midnight only, b[-1]: 16:30 only
    return d


if __name__ == "__main__":
    t = pd.concat([main(s) for s in ("sense", "uci")], ignore_index=True)
    t.to_csv(OUT / "ridge_root.csv", index=False, float_format="%.8g")
    pd.set_option("display.width", 200)
    print(t.round(4).to_string(index=False))

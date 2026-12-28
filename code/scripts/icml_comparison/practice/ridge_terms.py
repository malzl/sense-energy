"""Distance and size: the two terms that separate the expected optimism of two inputs in a ridge regression.

Date i is trained at inputs x_i(u) with weights w_i(u) that sum to one, m_i is its mean training input and
G = (sum_i sum_u w_i(u) x_i(u) x_i(u)' + lam I)^-1. For a fresh draw of the outcome with noise variance s2,
expected optimism at input t is 2 s2 x_i(t)' G m_i, so for two inputs s and t, in the norm |v|^2 = v' G v,

    difference / s2 = |x_i(t) - m_i|^2 - |x_i(s) - m_i|^2   (distance)
                    + |x_i(s)|^2 - |x_i(t)|^2               (size).

The script reports both terms for the ridge regressions of ridge.py, next to the difference measured by
cross-fitting, for dates trained at 16:30, at midnight, at both, divided between the two, or at all 17 origins.

    python ridge_terms.py sense
"""

import sys

import numpy as np
import pandas as pd
from ridge import ORIGINS, OUT, folds, inputs, rows

EARLY, LATE = 1, 16  # 16:30 and midnight among the 17 origins
DESIGNS = ("early", "late", "both", "divided", "all")


def weights(design, n):
    """Origins x dates. Dates 2k and 2k+1 form a pair, and the divided design trains one of them at each origin."""
    w = np.zeros((len(ORIGINS), n))
    if design == "early":
        w[EARLY] = 1
    elif design == "late":
        w[LATE] = 1
    elif design == "both":
        w[[EARLY, LATE]] = 0.5
    elif design == "divided":
        first = (np.arange(n) // 2 + np.arange(n)) % 2 == 0
        w[EARLY, first], w[LATE, ~first] = 1, 1
    else:
        w[:] = 1 / len(w)
    return w


def fit(a, w, y, lam):
    """Inverse of the penalised second moments, mean training inputs and coefficients."""
    use = np.flatnonzero(w.any(1))
    gram = sum((a[u] * w[u, :, None]).T @ a[u] for u in use)
    mean = sum(a[u] * w[u, :, None] for u in use)
    g = np.linalg.inv(gram + lam * np.eye(a.shape[2]))
    return g, mean, g @ (mean.T @ y)


def square(v, g):
    return np.einsum("ij,ij->i", v @ g, v)


def terms(a, mean, g, s, t):
    """Distance and size by date, in units of the noise variance."""
    return square(a[t] - mean, g) - square(a[s] - mean, g), square(a[s], g) - square(a[t], g)


def optimism(a, mean, g, t):
    return 2 * np.einsum("ij,ij->i", a[t] @ g, mean)


def main(src):
    x, _, day = rows(src)
    out = []
    for fixed in (False, True):
        parts = [inputs(x, known, fixed, day % 7) for known in ORIGINS]
        a, y = np.stack([q[0] for q in parts]), parts[0][1]
        n = len(y)
        for lam in (0.1, 1.0, 10.0):
            for design in DESIGNS:
                w = weights(design, n)
                early = w[EARLY] > 0 if design == "divided" else np.ones(n, bool)
                for rep in range(4):
                    f = folds(n, rep)
                    dist, size, o_s, o_t = (np.zeros(n) for _ in range(4))
                    inside, held = np.zeros((2, n)), np.zeros((2, n))
                    for k in range(5):
                        tr = f != k
                        g, mean, b = fit(a[:, tr], w[:, tr], y[tr], lam)
                        d, z = terms(a[:, tr], mean, g, EARLY, LATE)
                        dist[tr], size[tr] = dist[tr] + d / 4, size[tr] + z / 4
                        o_s[tr] += optimism(a[:, tr], mean, g, EARLY) / 4
                        o_t[tr] += optimism(a[:, tr], mean, g, LATE) / 4
                        for j, t in enumerate((EARLY, LATE)):
                            loss = ((y - a[t] @ b) ** 2).mean(1)
                            inside[j, tr] += loss[tr] / 4
                            held[j, ~tr] = loss[~tr]
                    for name, m in (("all", np.ones(n, bool)), ("early", early), ("late", ~early)):
                        if m.any() and (name == "all" or design == "divided"):
                            r = (held - inside)[:, m].mean(1)
                            out.append([src, fixed, lam, design, name, rep, m.sum(), dist[m].mean(), size[m].mean(),
                                        o_s[m].mean(), o_t[m].mean(), *r, *held[:, m].mean(1)])
    d = pd.DataFrame(out, columns=["src", "fixed", "lam", "design", "dates", "rep", "n", "distance", "size", "expected_early",
                                   "expected_late", "measured_early", "measured_late", "held_early", "held_late"])
    np.testing.assert_allclose(d.expected_early - d.expected_late, d.distance + d["size"], rtol=1e-6, atol=1e-9)
    d.to_csv(OUT / f"ridge_terms_{src}.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main(sys.argv[1])

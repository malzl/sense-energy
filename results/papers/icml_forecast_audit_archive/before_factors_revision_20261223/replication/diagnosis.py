"""Finite sample bounds on the effect of training assignments."""

import numpy as np
from scipy.stats import binom


def boundary(n, alpha):
    # reflection at h gives P(max>=h) = P(Wn>=h) + P(Wn>h)
    h = np.arange(1, n + 2)
    c = (n + h - 1) // 2
    tail = binom.sf(c, n, 0.5) + binom.sf((n + h) // 2, n, 0.5)
    return int(np.flatnonzero(tail <= alpha)[0])


def distance(x, c, return_curve=False):
    x = np.asarray(x, float)
    idx = np.argsort(-abs(x))
    a = abs(x[idx])
    s = np.sign(x[idx]).cumsum()
    widths = a - np.r_[a[1:], 0]
    cost = widths.dot(np.maximum(s - c, 0))
    if return_curve:
        return cost, a, s
    return cost


def solve(x, c):
    # Shrink excess positive magnitudes until paired, then clear leftovers.
    idx = np.argsort(-abs(x))
    y = np.array(x, float)
    excess = []
    current = 0
    for i in idx:
        if x[i] > 0:
            if current < c:
                current += 1
            else:
                excess.append(i)
        elif x[i] < 0:
            if excess:
                y[excess.pop()] = -x[i]
            else:
                current -= 1
    y[excess] = 0
    return y


def matrix(cr, b):
    ix = np.arange(len(b))
    m = cr[ix, b]
    a = cr[ix, 1 - b]
    return np.stack([m[:, 0], m[:, 1], a[:, 0], a[:, 1]], 1)


def contrast(cr, b):
    x, y, z, w = matrix(cr, b).T
    return ((y + z) - (x + w)) / 2

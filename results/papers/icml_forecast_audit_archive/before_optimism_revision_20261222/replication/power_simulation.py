"""Exact conditional power by recursion, with an independent Monte Carlo check."""
from functools import lru_cache

import numpy as np
import pandas as pd

from analyse import ALPHA, DEST
from diagnosis import boundary

N = 712
TRIALS = 100_000
SEED = 52078


def positive_mass(w, p):
    """Distribution of total positive weight, monotone in the signed mean."""
    mass = np.ones(1)
    for weight, prob in zip(w[::-1], p[::-1]):
        nxt = np.zeros(len(mass) + weight)
        nxt[:-weight] = (1 - prob) * mass
        nxt[weight:] += prob * mass
        mass = nxt
    np.testing.assert_allclose(mass.sum(), 1, atol=1e-12, rtol=0)
    return mass


def walk_tail(w, p, h):
    """Probability of reaching h at the end of at least one tied group."""
    if h <= 0:
        return 1.
    live = np.ones(1)
    hit = 0.
    for i, prob in enumerate(p, start=1):
        nxt = np.empty(i + 1)
        nxt[:-1] = (1 - prob) * live
        nxt[-1] = 0
        nxt[1:] += prob * live
        if i == len(w) or w[i] != w[i - 1]:
            first = (i + h + 1) // 2
            hit += nxt[first:].sum()
            nxt[first:] = 0
        live = nxt
    return hit


def fraction(above, at):
    """Spend exactly alpha under the null by randomising at the last atom."""
    f = (ALPHA - above) / at
    assert 0 <= f <= 1
    return f


@lru_cache(maxsize=6)
def cutoffs(weights):
    w = np.asarray(weights)
    fair = np.full(len(w), .5)
    mass = positive_mass(w, fair)
    tail = mass[::-1].cumsum()[::-1]
    k = int(np.flatnonzero(tail >= ALPHA)[-1])
    mean_above = mass[k + 1:].sum()
    mean_f = fraction(mean_above, mass[k])
    lo, hi = 0, len(w) + 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        if walk_tail(w, fair, m) > ALPHA:
            lo = m
        else:
            hi = m
    walk_above = walk_tail(w, fair, hi)
    walk_f = fraction(walk_above, walk_tail(w, fair, lo) - walk_above)
    if np.all(np.diff(w) < 0):
        assert lo == boundary(len(w), ALPHA)
    return k, mean_f, mean_above, lo, walk_f, walk_above


def simulate(w, p, k, f, c, g, seed):
    rng = np.random.default_rng([SEED, seed])
    ends = np.flatnonzero(w != np.r_[w[1:], 0])
    counts = np.zeros(2, dtype=int)
    for start in range(0, TRIALS, 1024):
        m = min(1024, TRIALS - start)
        successes = rng.random((m, len(p))) < p
        weighted = successes @ w
        height = (2 * successes.cumsum(axis=1, dtype=np.int16)[:, ends] - (ends + 1)).max(axis=1)
        counts[0] += ((weighted > k) | ((weighted == k) & (rng.random(m) < f))).sum()
        counts[1] += ((height > c) | ((height == c) & (rng.random(m) < g))).sum()
    return counts / TRIALS


def scenarios():
    w = np.arange(N, 0, -1)
    dense = np.full(N, .575)
    yield "fair", w, np.full(N, .5)
    yield "diffuse", w, dense
    yield "largest_quarter", w, np.where(w > 3 * N / 4, .8, .5)
    yield "smallest_three_quarters", w, np.where(w > 3 * N / 4, .5, .6)
    skew = w.copy()
    skew[:22] *= 10
    yield "skew", skew, dense
    yield "four_tied_groups", np.repeat([4, 3, 2, 1], N // 4), dense
    yield "all_tied", np.ones_like(w), dense


def main():
    rows = []
    for i, (name, w, p) in enumerate(scenarios()):
        assert (w > 0).all() and (np.diff(w) <= 0).all()
        assert np.isclose(p.mean(), .5 if name == "fair" else .575)
        k, f, mean_size, c, g, walk_size = cutoffs(tuple(w))
        mass = positive_mass(w, p)
        mean = mass[k + 1:].sum() + f * mass[k]
        strict = walk_tail(w, p, c + 1)
        walk = strict + g * (walk_tail(w, p, c) - strict)
        if name == "fair":
            np.testing.assert_allclose([mean, walk], ALPHA, rtol=1e-10)
        if name == "all_tied":
            np.testing.assert_allclose(mean, walk, rtol=1e-10)
        mc = simulate(w, p, k, f, c, g, i)
        exact = np.array([mean, walk])
        assert (abs(mc - exact) < 6 * np.sqrt(exact * (1 - exact) / TRIALS) + 1 / TRIALS).all()
        rows.append(dict(scenario=name, n=N, alpha=ALPHA, mean_cutoff_positive_mass=k,
                         mean_boundary_probability=f, mean_size_strict=mean_size,
                         walk_cutoff=c, walk_boundary_probability=g, walk_size_strict=walk_size,
                         mean_power=mean, walk_power=walk,
                         trials=TRIALS, mean_simulation=mc[0], walk_simulation=mc[1]))
        print(name, mean, walk, mc, flush=True)
    DEST.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(DEST / "power_simulation.csv", index=False)


if __name__ == "__main__":
    main()

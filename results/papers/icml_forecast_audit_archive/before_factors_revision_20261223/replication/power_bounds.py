"""Bound exact sign-flip tail probabilities by discretising normalised weights."""

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

from power import ALPHA, DEST, KEY, groups

GRID = 100_000


def polynomial_mass(r):
    """Distribution of integer positive weight via generating polynomials."""
    if len(r) == 1:
        a = np.zeros(r[0] + 1)
        a[0] = .5
        a[-1] += .5
        return a
    j = len(r) // 2
    return fftconvolve(polynomial_mass(r[:j]), polynomial_mass(r[j:]))


def bracket(x, grid=GRID):
    z = x * (grid / np.linalg.norm(x))
    positive = np.abs(z)
    r = np.rint(positive).astype(np.int64)
    error = np.abs(positive - r).sum() + 1.e-6
    mass = polynomial_mass(r)
    np.testing.assert_allclose(mass.sum(), 1, atol=1e-10, rtol=0)
    assert mass[mass < 0].sum() > -1.e-10
    # The signed integer sum is twice the positive weight minus the total.
    k = (z.sum() + r.sum()) / 2
    lo = mass[max(0, int(np.ceil(k + error / 2))):].sum()
    hi = mass[max(0, int(np.ceil(k - error / 2))):].sum()
    return max(0., lo), min(1., hi)


def main():
    table = pd.read_csv(DEST / "power_empirical.csv")
    near = table[(table.mc_lo99 <= ALPHA) & (table.mc_hi99 >= ALPHA)]
    check = near.set_index(KEY).index
    rows = []
    for _, items in sorted(groups().items()):
        for row, x in items:
            if tuple(row[k] for k in KEY) not in check:
                continue
            lo, hi = bracket(x)
            rows.append(dict(**row, grid=GRID, tail_lower=lo, tail_upper=hi))
            print(rows[-1], flush=True)
    assert len(rows) == len(check)
    pd.DataFrame(rows, columns=KEY + ["grid", "tail_lower", "tail_upper"]).to_csv(
        DEST / "power_bounds.csv", index=False)


if __name__ == "__main__":
    main()

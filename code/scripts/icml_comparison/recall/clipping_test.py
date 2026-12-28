"""Check the equality case for optimal clipping and the distance bound.

Run pytest on this file for the exhaustive checks. After the assignment
experiments, run this file directly to display aggregate comparisons only.
"""

from itertools import product

import numpy as np

from diagnosis import boundary, distance


def compare(x, c):
    """Return both mean bounds and check the equality condition at tied groups."""
    x = np.asarray(x, dtype=float)
    area, a, s = distance(x, c, return_curve=True)
    width = a - np.r_[a[1:], 0.]
    keep = width > 0
    # In increasing threshold order, ignore prefixes that split equal magnitudes.
    excess = (s[keep] - c)[::-1]
    clipped = np.cumsum(excess * width[keep][::-1]).max(initial=0.)
    strict = np.any(np.logical_and(np.maximum.accumulate(excess < 0), excess > 0))
    if strict:
        assert area > clipped
    else:
        np.testing.assert_allclose(area, clipped, rtol=1e-12, atol=1e-12)
    return area / len(x), clipped / len(x), bool(strict)


def test_plateaus_and_strict_deficits():
    # A plateau can come first or separate two intervals of strict surplus.
    assert compare([3, 2, -1], 1) == (1 / 3, 1 / 3, False)
    assert compare([5, 3, -2, 1], 1) == (.5, .5, False)
    # A strict deficit before a surplus can reduce the clipped bound to zero.
    assert compare([3, 3, -1, -1], 1) == (.5, .25, True)
    assert compare([2, 2, -1, -1], 1) == (.25, 0., True)
    assert compare([3, 3, -1, -1], 0) == (1., 1., False)
    # No surplus, including exact cancellation within tied groups.
    assert compare([0, 0], 0) == (0., 0., False)
    assert compare([1, 1, -1, -1, 0], 0) == (0., 0., False)
    assert compare([-4, -1, 1], 1) == (0., 0., False)


def test_exhaustive_clipping():
    # Dyadic knots give exact sums with unequal widths. They include every
    # possible breakpoint as well as candidates inside linear segments.
    knots = np.array([0., .25, 1.5, 4.])
    values = np.unique(np.r_[knots, -knots])
    for n in range(1, 6):
        x = np.array(list(product(values, repeat=n)))
        h = np.column_stack([(x > t).sum(1) - (x < -t).sum(1) for t in knots[:-1]])
        direct = np.column_stack([np.clip(x, -t, t).sum(1) for t in knots])
        widths = np.diff(knots)
        curves = np.array([distance(row, 0, return_curve=True)[1:] for row in x])
        a, s = curves[:, 0], curves[:, 1]
        ordered = np.flatnonzero((np.diff(x, axis=1) >= 0).all(axis=1))
        sorted_widths = a - np.pad(a[:, 1:], ((0, 0), (0, 1)))
        for c in range(n + 1):
            area = (np.maximum(s - c, 0) * sorted_widths).sum(1)
            q = direct - c * knots
            # R minus each clipped value equals the integrated earlier
            # deficit plus the remaining surplus. All amounts omit 1/n.
            loss = np.maximum(c - h, 0) * widths
            gain = np.maximum(h - c, 0) * widths
            for j in range(len(knots)):
                gap = loss[:, :j].sum(1) + gain[:, j:].sum(1)
                np.testing.assert_array_equal(area - q[:, j], gap)
            # Strict inequality occurs exactly when a strict deficit
            # precedes a later strict surplus. Equality includes R=0.
            strict = ((h < c).cumsum(axis=1).astype(bool) & (h > c)).any(axis=1)
            np.testing.assert_array_equal(area > q.max(1), strict)
            np.testing.assert_array_equal(area == q.max(1), ~strict)
            # Exercise the empirical routine on each distinct multiset.
            for j in ordered:
                assert compare(x[j], c) == (area[j] / n, q[j].max() / n, strict[j])


def empirical():
    """Repeat the descriptive comparison for the fits used by the power study."""
    from power import ALPHA, groups

    total = primary = positive = strict = primary_strict = 0
    for n, items in sorted(groups().items()):
        c = boundary(n, ALPHA)
        for key, x in items:
            area, clipped, differs = compare(x, c)
            main = (key["subset"] == "fit" and key["regime"] == "fixed"
                    and key["model"] in ("tiny", "mini"))
            total += 1
            primary += main
            positive += area > 0
            strict += differs
            primary_strict += main and differs
            if differs:
                # Check the clipping maximum directly at all observed magnitudes.
                best = max(np.clip(x, -t, t).sum() - c * t for t in np.r_[0., np.abs(x)])
                np.testing.assert_allclose(best / n, clipped, rtol=1e-10, atol=1e-12)
                print(*key.values(), f"n={n} c={c} area={area:.10g} clipped={clipped:.10g}")
    print(f"Primary training comparisons with strict inequality {primary_strict}/{primary}")
    print(f"All comparisons with strict inequality {strict}/{total}, positive distance {positive}")


if __name__ == "__main__":
    empirical()

"""Audit exact ramp and capacity constraints with independent linear programs."""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

C, B = 0.2, 0.4  # One hour per reading.
ATOL = 1e-8


def change(x):
    return float(np.abs(np.diff(x)).max())


def sharp_minimum(x):
    """Use all partial sums rather than the revision algorithm."""
    desc = np.sort(x)[::-1]
    return max(0.0, x.max() - C, ((desc.cumsum() - B) / np.arange(1, len(x) + 1)).max())


def admissible_ramps(d, q):
    lower = change(d)
    top = lower
    for i in np.flatnonzero(d == 0):
        for j in (i - 1, i + 1):
            if 0 <= j < len(d):
                top = max(top, q + d[j])
    return lower, top


def linear_programs(x, d, q, a):
    """Minimise r subject to the capacity boxes, all adjacent inequalities and one equality.

    Variables are all readings followed by the radius. Each oriented edge is tried as
    an equality and the smallest objective among the feasible programs is returned.
    No distance formula, envelope construction or greedy selection enters the LPs.
    """
    t = len(x)
    eye = np.eye(t)
    diff = np.diff(eye, axis=0)
    pairs = np.concatenate([diff, -diff])
    constraints = np.column_stack([np.concatenate([eye, -eye]), -np.ones(2 * t)])
    ramp_constraints = np.column_stack([pairs, np.zeros(len(pairs))])
    lhs = np.concatenate([constraints, ramp_constraints])
    rhs = np.r_[x, -x, np.full(len(pairs), a)]
    costs = np.r_[np.zeros(t), 1.0]
    bounds = [(q + z, q + z) if z > 0 else (0.0, q) for z in d] + [(0.0, None)]
    radii = np.full(len(pairs), np.inf)
    with warnings.catch_warnings():
        # SciPy forwards the native HiGHS thread option with this warning.
        warnings.filterwarnings("ignore", "Unrecognized options detected.*", OptimizeWarning)
        for k, edge in enumerate(ramp_constraints):
            outcome = linprog(
                costs,
                A_ub=lhs,
                b_ub=rhs,
                A_eq=edge[None],
                b_eq=[a],
                bounds=bounds,
                method="highs",
                options={"threads": 1, "primal_feasibility_tolerance": 1e-9},
            )
            if outcome.status == 0:
                radii[k] = outcome.fun
            elif outcome.status != 2:
                raise RuntimeError(outcome.message)
    return radii, pairs


def cases(repeats):
    rng = np.random.default_rng(62537)
    for t in range(2, 10):
        for trial in range(repeats):
            mode = trial % 6
            d = np.zeros(t)
            if mode == 0:
                # A single binding power constraint, sometimes at an endpoint.
                d[rng.integers(t)] = C
            elif mode == 1:
                d[rng.choice(t, 2, replace=False)] = C
            elif mode == 2:
                # Positive throughout, no free readings and zero ramp.
                d[:] = B / t
            elif mode == 3:
                # All readings positive but with distinct values when t >= 3.
                d[:] = rng.uniform(1, 1.3, size=t) if t > 2 else 1
                d *= B / d.sum()
            elif mode == 4:
                # A binding energy constraint with at least one free reading for t >= 4.
                nz = rng.choice(t, min(3, t), replace=False)
                d[nz] = rng.uniform(1, 1.4, size=len(nz)) if t > 2 else 1
                d *= B / d.sum()
            else:
                d[:] = rng.random(size=t) * C / t
                d[rng.integers(t)] = C
                if t >= 3:
                    d[rng.choice(np.flatnonzero(d < C))] = 0
            m = [0.0, 0.5, 1.5, rng.uniform(0.2, 1.0)][(trial + t) % 4]
            x = np.where(d > 0, m + d, rng.uniform(0, m, size=t))
            if trial % 2:
                x[d == 0] = m
            assert np.isclose(sharp_minimum(x), m)
            np.testing.assert_allclose(np.maximum(x - m, 0), d, atol=1e-14)
            q = [0.0, m, rng.uniform(0.01, 0.25), rng.uniform(0.4, 2.0)][(2 * t + trial // 2) % 4]
            lower, upper = admissible_ramps(d, q)
            targets = np.unique([lower, upper, rng.uniform(lower, upper), upper + 0.25])
            if lower > 1e-3:
                targets = np.r_[targets, 0.5 * lower]
            for a in targets:
                yield x, m, d, q, a
            yield x, m, d, m, change(x)


def lower_bound(x, d, q, a):
    """Dense O(T squared) expansion of the four constraints at each reading and edge."""
    i = np.arange(len(x))
    penalty = a * np.abs(i[:, None] - i)
    floor = np.where(d > 0, q + d, 0.0)
    ceiling = q + d
    low = np.maximum(0, (floor - penalty).max(1))
    high = (ceiling + penalty).min(1)
    if np.any(low > high + 1e-12):
        return np.inf
    down, up = (x - penalty).max(1), (x + penalty).min(1)
    need = max(0.0, (low - up).max(), (down - high).max(), 0.5 * (down - up).max())
    candidates = []
    for p, r in zip(*np.where(np.abs(i[:, None] - i) == 1), strict=True):
        if high[p] - low[r] + 1e-12 >= a:
            candidates.append(
                max(need, down[r] + a - high[p], low[r] + a - up[p], (down[r] + a - up[p]) / 2)
            )
    return min(candidates, default=np.inf)


def audit(repeats, solver=None):
    feasible = impossible = programs = 0
    worst = 0.0
    matches = clipped = 0
    for x, m, d, q, a in cases(repeats):
        radii, pairs = linear_programs(x, d, q, a)
        programs += len(radii)
        radius = radii.min()
        lower, upper = admissible_ramps(d, q)
        assert np.isfinite(radius) == (lower - ATOL <= a <= upper + ATOL)
        bound = lower_bound(x, d, q, a)
        assert np.isclose(radius, bound, atol=ATOL, rtol=0)
        if not np.isfinite(radius):
            impossible += 1
            if solver is not None and (m > 0 or q == 0):
                y, achieved_a, _ = solver(x, m, q, a)
                expected_a = np.clip(a, lower, upper)
                np.testing.assert_allclose(achieved_a, expected_a, rtol=0, atol=ATOL)
                np.testing.assert_allclose(change(y), expected_a, rtol=0, atol=ATOL)
                np.testing.assert_allclose(sharp_minimum(y), q, rtol=0, atol=ATOL)
                np.testing.assert_allclose(np.maximum(y - q, 0), d, rtol=0, atol=ATOL)
                clipped += 1
            continue
        feasible += 1
        worst = max(worst, abs(radius - bound))
        # The empirical correction leaves zero capacity fixed. The LP also tests
        # the wider mathematical family with positive q for a saturated d at m=0.
        if solver is not None and (m > 0 or q == 0):
            y, achieved_a, reported = solver(x, m, q, a)
            np.testing.assert_allclose(achieved_a, a, rtol=0, atol=ATOL)
            np.testing.assert_allclose(reported, radius, rtol=0, atol=ATOL)
            matches += 1
            assert np.isfinite(y).all() and np.min(y) >= -ATOL
            np.testing.assert_allclose(np.maximum(y - q, 0), d, rtol=0, atol=ATOL)
            np.testing.assert_allclose(sharp_minimum(y), q, rtol=0, atol=ATOL)
            np.testing.assert_allclose(change(y), a, rtol=0, atol=ATOL)
            achieved = np.max(np.abs(y - x))
            np.testing.assert_allclose(achieved, radius, rtol=0, atol=ATOL)
            # Among optimal orientations, the implementation prefers a largest
            # original directed change. Multiple tied adjacent pairs are possible.
            optimal = np.isclose(radii, radius, rtol=0, atol=1e-10)
            selected = np.isclose(pairs @ y, a, rtol=0, atol=ATOL)
            score = pairs @ x
            assert np.any(selected & optimal)
            assert score[optimal & selected].max() >= score[optimal].max() - ATOL
            worst = max(worst, abs(achieved - radius))
    print(programs, "linear programs,", feasible, "feasible and", impossible, "infeasible cases")
    print("Maximum absolute difference from the LP objective", worst)
    if solver is not None:
        print(matches, "exact targets and", clipped, "clipped targets verified against joint.solve")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the LP checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--lift", type=Path, help="directory with joint.py and transport.py")
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    if args.lift is not None:
        sys.path.insert(0, str(args.lift.resolve()))
        from joint import solve

        audit(args.repeats, solve)
    else:
        audit(args.repeats)

"""Finite conditional transport tests for a maximum absolute first difference.

The inputs must describe exact Cartesian coordinate restrictions given each row.
Use integer measurement ticks for exact support comparisons. Probability constraints
are solved in double precision. No forecast data or model packages are required.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isclose, isfinite

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

Law = Mapping[float, float]


@dataclass(frozen=True)
class Row:
    weight: float
    envelope: tuple[float, ...]
    fixed: tuple[bool, ...]
    # If true, every other entry must be STRICTLY below its ceiling.
    strict_free: bool = False

    def accepts(self, t, value):
        h = self.envelope[t]
        if self.fixed[t]:
            return value == h
        return value < h if self.strict_free else value <= h


@dataclass
class Solution:
    # Maximum attainable CDF for the threshold formulation, else None.
    cdf: float | None
    # Probability masses indexed by (input row number, trajectory).
    joint: dict[tuple[int, tuple[float, ...]], float]


def _probabilities(weights):
    weights = tuple(weights)
    if not all(isfinite(x) and x >= 0 for x in weights) or not isclose(
        sum(weights), 1.0, abs_tol=1.0e-10, rel_tol=0.0
    ):
        raise ValueError("Expected a probability distribution")


def _support(mu):
    _probabilities(mu.values())
    if not all(isfinite(x) and x >= 0 for x in mu):
        raise ValueError("Expected finite nonnegative support")
    return tuple(sorted(x for x, p in mu.items() if p))


def _witnesses(support, r, exact):
    """List legal palettes for one group, optionally fixing an edge at distance r."""
    if not exact or r == 0:
        yield support
        return
    for i, (a, b) in enumerate(zip(support, support[1:], strict=False)):
        for v in a:
            for w in b:
                if abs(v - w) == r:
                    yield support[:i] + ((v,), (w,)) + support[i + 2 :]


def _matrix(rows, n):
    indices, cols, values = [], [], []
    for i, row in enumerate(rows):
        for j, a in row.items():
            if a:
                indices.append(i)
                cols.append(j)
                values.append(a)
    return coo_matrix((values, (indices, cols)), shape=(len(rows), n)).tocsr()


def solve(
    marginals: Sequence[Law],
    rows: Sequence[Row],
    *,
    threshold: float | None = None,
    target: Law | None = None,
    exact: bool = False,
) -> Solution | None:
    """Maximise the CDF at one threshold or test stochastic order / exact law.

    Provide either threshold or target. With target, the default checks existence
    of a compatible ramp D and target variable R such that D <= R almost surely.
    exact=True requires the specified law itself. Return None if infeasible.
    """
    if (threshold is None) == (target is None) or (exact and target is None):
        raise ValueError("Specify a single threshold or a target distribution")
    if threshold is not None and (not isfinite(threshold) or threshold < 0):
        raise ValueError("Expected a finite nonnegative threshold")
    if not marginals:
        raise ValueError("At least one time is required")
    values = tuple(_support(mu) for mu in marginals)
    _probabilities(row.weight for row in rows)
    # None denotes the unbounded complement in the single threshold test.
    levels = (threshold, None) if target is None else _support(target)
    eq, rhs, le = [], [], []
    objective = []
    groups = []

    def conservation(mass):
        eq.append(defaultdict(float))
        rhs.append(mass)
        return eq[-1]

    def variable(coeff=0.0):
        objective.append(coeff)
        return len(objective) - 1

    def at_most(left, right):
        # A missing right hand prefix means zero.
        if left == right:
            return
        le.append({left: 1.0})
        if right is not None:
            le[-1][right] = -1.0

    def shifted_cdf(a, fa, b, fb, r):
        # For increasing s in a, locate the final atom of b at most r above s.
        j = 0
        for s, fi in zip(a, fa, strict=True):
            while j < len(b) and b[j] - s <= r:
                j += 1
            if j < len(b):  # otherwise the bound is just the total group mass
                at_most(fi, fb[j - 1] if j else None)

    atoms = [{v: conservation(mu[v]) for v in vs} for vs, mu in zip(values, marginals, strict=True)]
    allocation = [conservation(row.weight) for row in rows]
    requested = {} if target is None else {r: conservation(target[r]) for r in levels}
    for k, row in enumerate(rows):
        if len(row.envelope) != len(values) or len(row.fixed) != len(values):
            raise ValueError("Row and marginal dimensions differ")
        allowed = tuple(tuple(v for v in vs if row.accepts(t, v)) for t, vs in enumerate(values))
        if not all(allowed):
            continue
        for r in levels:
            for support in _witnesses(allowed, r, exact):
                q = variable(-1.0 if target is None and r is not None else 0.0)
                allocation[k][q] = 1.0
                if target is not None:
                    requested[r][q] = 1.0
                cdfs = []
                for i, vs in enumerate(support):
                    # Only prefix masses are variables. The final prefix is q.
                    f = [variable() for _ in vs[:-1]] + [q]
                    for j, v in enumerate(vs):
                        atoms[i][v][f[j]] += 1.0
                        if j:
                            at_most(f[j - 1], f[j])
                            atoms[i][v][f[j - 1]] -= 1.0
                    cdfs.append(f)
                    if i and r is not None:
                        a, b = support[i - 1], support[i]
                        fa, fb = cdfs[i - 1], cdfs[i]
                        shifted_cdf(a, fa, b, fb, r)
                        shifted_cdf(b, fb, a, fa, r)
                groups.append((k, q, support, cdfs))
    n = len(objective)
    if n == 0:
        return None
    res = linprog(
        objective,
        A_ub=_matrix(le, n),
        b_ub=np.zeros(len(le)),
        A_eq=_matrix(eq, n),
        b_eq=rhs,
        bounds=(0, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1.0e-9, "dual_feasibility_tolerance": 1.0e-9},
    )
    if res.status == 2:
        return None
    if not res.success:
        raise RuntimeError(res.message)

    # Couple all coordinates of each group at the same rank. Each interval
    # between successive CDF jumps represents a single atom of the joint law.
    joint = defaultdict(float)
    for k, q, vs, cdfs in groups:
        mass = res.x[q]
        if mass <= 0.0:
            continue
        c = [np.maximum.accumulate(np.clip(res.x[f], 0, mass)) for f in cdfs]
        breaks = np.unique(np.concatenate(([0.0], *c)))
        for left, right in zip(breaks, breaks[1:], strict=False):
            if right - left <= 1.0e-12:
                continue
            rank = 0.5 * (left + right)
            path = tuple(v[np.searchsorted(f, rank)] for v, f in zip(vs, c, strict=True))
            joint[(k, path)] += right - left
    return Solution(float(-res.fun) if target is None else None, dict(joint))

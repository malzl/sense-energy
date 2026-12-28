"""Cross-check ramp_lp against explicit enumeration of complete trajectories."""

import csv
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from ramp_lp import Row, solve
from scipy.optimize import linprog


def ramp(x):
    return max((abs(a - b) for a, b in zip(x, x[1:], strict=False)), default=0)


def envelope(x, cap, budget):
    # Independent evaluation of the minimum residual peak at a box or sum limit.
    m = max(0, max(x) - cap)
    if budget is not None:
        cumulative = np.cumsum(sorted(x, reverse=True))
        m = max(m, max((s - budget) / k for k, s in enumerate(cumulative, 1)))
    h = tuple(max(m, v) for v in x)
    return h, tuple(v > m for v in h)


def panel(paths, weights, cap, budget):
    mu = [defaultdict(float) for _ in paths[0]]
    masses = defaultdict(float)
    for x, p in zip(paths, weights, strict=True):
        for i, v in enumerate(x):
            mu[i][v] += p
        masses[envelope(x, cap, budget)] += p
    rows = [Row(p, h, forced) for (h, forced), p in masses.items()]
    return mu, rows


def enumerate_paths(mu, rows, cap, budget):
    """One variable for each complete path, with no CDF coupling construction."""
    atoms = [(i, v) for i, col in enumerate(mu) for v in col]
    rhs = [mu[i][v] for i, v in atoms] + [row.weight for row in rows]
    labels = [r.envelope for r in rows]
    columns, d = [], []
    for path in product(*mu):
        h, _ = envelope(path, cap, budget)
        if h in labels:
            columns.append([path[i] == v for i, v in atoms] + [h == label for label in labels])
            d.append(ramp(path))
    return np.array(columns, dtype=float).T, np.array(rhs), np.asarray(d)


def reference(full, *, threshold=None, target=None, exact=False):
    a, b, d = full
    if not len(d):
        return None
    if target is None:
        result = linprog(-(d <= threshold).astype(float), A_eq=a, b_eq=b, method="highs")
    else:
        levels = sorted(set(d) | set(target))
        f = np.array([d <= r for r in levels], dtype=float)
        t = [sum(w for v, w in target.items() if v <= r) for r in levels]
        if exact:
            result = linprog(
                np.zeros(len(d)), A_eq=np.vstack((a, f)), b_eq=np.r_[b, t], method="highs"
            )
        else:
            result = linprog(
                np.zeros(len(d)), A_eq=a, b_eq=b, A_ub=-f, b_ub=-np.array(t), method="highs"
            )
    if result.status == 2:
        return None
    assert result.success, result.message
    return -result.fun


def audit(solution, mu, rows, cap, budget, *, threshold=None, target=None, exact=False):
    recovered = [defaultdict(float) for _ in mu]
    masses = np.zeros(len(rows))
    law = defaultdict(float)
    for (k, x), p in solution.joint.items():
        assert p > 0
        assert envelope(x, cap, budget)[0] == rows[k].envelope
        for i, v in enumerate(x):
            assert v in mu[i]
            recovered[i][v] += p
        masses[k] += p
        law[ramp(x)] += p
    np.testing.assert_allclose(masses, [r.weight for r in rows], atol=1e-8, rtol=0.0)
    for raw, est in zip(mu, recovered, strict=True):
        for v in raw:
            assert abs(raw[v] - est[v]) < 1e-8
    if threshold is not None:
        mass = sum(p for d, p in law.items() if d <= threshold)
        assert abs(mass - solution.cdf) < 1e-8
    else:
        for r in set(law) | set(target):
            f = sum(p for d, p in law.items() if d <= r)
            g = sum(p for d, p in target.items() if d <= r)
            assert f >= g - 1e-8
            if exact:
                assert abs(f - g) < 1e-8


def numerical_check():
    rng = np.random.default_rng(413)
    counts = defaultdict(lambda: [0, 0, 0.0, 0])
    for budget in (None, 1):
        for n in range(1, 5):
            for _ in range(10):
                # Small integer supports, ties, weights and repeated envelopes.
                x = rng.integers(0, 5, size=(6, n)).tolist()
                p = rng.integers(1, 6, size=6)
                p = p / p.sum()
                mu, rows = panel(x, p, 1, budget)
                full = enumerate_paths(mu, rows, 1, budget)
                targets = [defaultdict(float) for _ in range(3)]
                for path, w in zip(x, p, strict=True):
                    targets[0][ramp(path)] += w
                    targets[1][rng.integers(0, 5)] += w
                targets[2][rng.integers(0, 5)] = 1.0
                tests = [dict(threshold=r) for r in range(5)]
                tests += [dict(target=t, exact=e) for t in targets for e in (False, True)]
                for test in tests:
                    est = solve(mu, rows, **test)
                    ref = reference(full, **test)
                    assert (est is None) == (ref is None), (test, x, p)
                    objective = (
                        "threshold"
                        if "threshold" in test
                        else ("exact" if test["exact"] else "order")
                    )
                    key = ("power" if budget is None else "power_and_energy", objective)
                    s = counts[key]
                    s[0] += 1
                    if est is not None:
                        s[1] += 1
                        if "threshold" in test:
                            assert abs(est.cdf - ref) < 1e-8
                            s[2] = max(s[2], abs(est.cdf - ref))
                        audit(est, mu, rows, 1, budget, **test)
                        s[3] += 1
    return counts


def examples():
    # Each threshold passes separately, but simultaneous stochastic order fails.
    mu, rows = panel([(9, 7, 4), (9, 8, 5)], [0.5, 0.5], 1, None)
    a = solve(mu, rows, threshold=2)
    b = solve(mu, rows, threshold=3)
    assert a.cdf == 0.5 and b.cdf == 1.0
    assert solve(mu, rows, target={2: 0.5, 3: 0.5}) is None
    assert solve(mu, rows, target={4: 1.0}) is not None
    assert solve(mu, rows, target={4: 1.0}, exact=True) is None
    assert solve(mu, rows, target={2: 0.5, 4: 0.5}, exact=True) is not None
    # Incompatible time marginal, even with no effective ramp limit.
    assert solve([{8: 1.0}, *mu[1:]], rows, threshold=10) is None
    # Preserving all ties can exclude a compatible peak response law.
    assert solve([{2: 1.0}, {1: 1.0}], [Row(1.0, (2, 1), (True, False))], threshold=1)
    assert solve([{2: 1.0}, {1: 1.0}], [Row(1.0, (2, 1), (True, False), True)], threshold=1) is None


if __name__ == "__main__":
    examples()
    checks = numerical_check()
    with Path(__file__).with_name("checks.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "limits",
                "test",
                "comparisons",
                "feasible",
                "max_abs_cdf_difference",
                "joint_laws_verified",
            ]
        )
        for key, (n, k, err, verified) in checks.items():
            writer.writerow([*key, n, k, err if key[1] == "threshold" else "", verified])
    print(
        f"{sum(r[0] for r in checks.values())} comparisons agreed with exhaustive path enumeration"
    )

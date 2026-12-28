"""Analytic validation under independent uniform delivery in each period."""

import sys
from itertools import product

from alternatives import CAPS, SCALES, action, load
from controls import HERE, B, njit, np, pd
from success_controls import TARGETS
from success_test import selected

MINIMUM = 0.90
EXPECTED = (1.0 + MINIMUM) / 2.0
CAPGRID = np.unique(np.r_[np.asarray(CAPS) / 100.0, np.asarray(TARGETS) / 100.0 / MINIMUM])
GRID = np.array(list(product(CAPGRID, SCALES, (0.0, 1.0))), dtype=float)
# Order n integrates polynomials of degree 2n-1 on each interval.
NODES = np.zeros((26, 25))
WEIGHTS = np.zeros((26, 25))
for n in range(1, 26):
    x, w = np.polynomial.legendre.leggauss(n)
    NODES[n, :n] = x
    WEIGHTS[n, :n] = w


@njit
def score_day(y, a, peak, lower, upper):
    # The achieved reduction is min(M, min_i(M-y_i + D_i a_i)).
    # Compute its mean by integration and survival at .02, .05 and .10.
    # lower and upper are scratch vectors for the at most 48 active slots.
    hi = peak
    p2 = 1.0 if peak >= 0.02 - 1.0e-13 else 0.0
    p5 = 1.0 if peak >= 0.05 - 1.0e-13 else 0.0
    p10 = 1.0 if peak >= 0.10 - 1.0e-13 else 0.0
    for i in range(len(y)):
        distance = peak - y[i]
        end = distance + a[i]
        hi = min(hi, end)
        if distance < 0.1 - 1.0e-13:
            if a[i] <= 0.0:
                p10 = 0.0
                if distance < 0.05 - 1.0e-13:
                    p5 = 0.0
                if distance < 0.02 - 1.0e-13:
                    p2 = 0.0
            else:
                width = (1.0 - MINIMUM) * a[i]
                p10 *= min(1.0, max(0.0, (end - 0.1) / width))
                if distance < 0.05 - 1.0e-13:
                    p5 *= min(1.0, max(0.0, (end - 0.05) / width))
                if distance < 0.02 - 1.0e-13:
                    p2 *= min(1.0, max(0.0, (end - 0.02) / width))
    if hi <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    count = 0
    for i in range(len(y)):
        lo = peak - y[i] + MINIMUM * a[i]
        if lo < hi:
            k = count
            while k > 0 and lower[k - 1] > lo:
                lower[k] = lower[k - 1]
                upper[k] = upper[k - 1]
                k -= 1
            lower[k] = lo
            upper[k] = peak - y[i] + a[i]
            count += 1
    if count == 0:
        avg = hi
    else:
        avg = lower[0]
        for q in range(count):
            right = hi if q == count - 1 else lower[q + 1]
            span = right - lower[q]
            if span <= 1.0e-14:
                continue
            order = (q + 3) // 2
            integral = 0.0
            for j in range(order):
                x = lower[q] + 0.5 * span * (NODES[order, j] + 1.0)
                s = 1.0
                for i in range(q + 1):
                    s *= (upper[i] - x) / (upper[i] - lower[i])
                integral += s * WEIGHTS[order, j]
            avg += 0.5 * span * integral
    return 100 * avg, 100 * p2, 100 * p5, 100 * p10


@njit
def score(y, a):
    n, t = y.shape
    lower = np.empty(t)
    upper = np.empty(t)
    z = np.empty((4, n))
    for j in range(n):
        z[:, j] = score_day(y[j], a[j], y[j].max(), lower, upper)
    return z


@njit
def search(y, f, alpha, rho, grid, weights):
    n, t = y.shape
    lower = np.empty(t)
    upper = np.empty(t)
    levels = np.empty(t)
    totals = np.zeros((len(grid), 4))
    commands = np.empty((len(grid), t))
    for j in range(n):
        tank = np.full(len(grid), B)
        for i in range(t):
            shift = 0.0 if i == 0 else alpha * (y[j, i - 1] - f[j, i - 1])
            current = max(0.0, (f[j, i] + shift) / EXPECTED)
            for s in range(i, t):
                val = max(0.0, (f[j, s] + shift) / EXPECTED)
                q = s - i
                while q > 0 and levels[q - 1] < val:
                    levels[q] = levels[q - 1]
                    q -= 1
                levels[q] = val
                shift *= rho
            for k in range(len(grid)):
                amount = action(
                    levels, t - i, current, tank[k], grid[k, 0], grid[k, 1], grid[k, 2] > 0.0
                )
                commands[k, i] = amount
                tank[k] -= amount
        peak = y[j].max()
        for k in range(len(grid)):
            z = score_day(y[j], commands[k], peak, lower, upper)
            for idx in range(4):
                totals[k, idx] += weights[j] * z[idx]
    return totals


def tune(domain):
    assert domain in ("nhs", "electricity")
    m, profiles, y, _, _, _ = load(domain, False)
    weights = 1.0 / m.groupby("j").j.transform("size").to_numpy()
    weights /= weights.sum()
    settings = pd.read_csv(HERE / f"rolling_validation_{domain}.csv")
    weight = selected("hybrid", domain).set_index("target").weight
    candidates = []
    for i, cfg in settings.iterrows():
        totals = search(y, profiles[cfg.stat], cfg.alpha, cfg.rho, GRID, weights)
        tbl = pd.DataFrame(GRID, columns=["cap", "scale", "redistribute"])
        tbl["stat"], tbl["alpha"], tbl["rho"] = cfg.stat, cfg.alpha, cfg.rho
        tbl["reduction"] = totals[:, 0]
        for j, g in enumerate(TARGETS):
            tbl[f"hit_{g}"] = totals[:, j + 1]
        candidates.append(tbl)
        if i % 5 == 0:
            print(domain, "continuous", i + 1, flush=True)
    table = pd.concat(candidates, ignore_index=True)
    for g in TARGETS:
        u = table.reduction + weight.loc[g] * table[f"hit_{g}"]
        table[f"selected_{g}"] = False
        table.loc[u.idxmax(), f"selected_{g}"] = True
        print(domain, g, round(u.max(), 4), flush=True)
    table.to_csv(
        HERE / f"derating_continuous_{domain}.csv", mode="x", index=False, float_format="%.15g"
    )


if __name__ == "__main__":
    tune(sys.argv[1])

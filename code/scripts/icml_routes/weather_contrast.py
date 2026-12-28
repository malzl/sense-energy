"""When a four-member archive recovers a difference but neither score.

Contains ECMWF open data. Evaluate the same frozen comparison at each size.
"""

import numpy as np
from weather_budget import thin
from weather_size import N, select
from weather_updates import splits

M = 4
SIZE = 0.5


def losses(n):
    p = np.arange(n + 1)[:, None] / n
    h = SIZE * p * (1 - p) * (2 * p - 1)
    y = np.array([0, 1])
    return (p + h - y) ** 2, (p - h - y) ** 2


def integrate(x, y, gap):
    """Integral of a difference in Brier losses for threshold CDFs.

    Between consecutive sorted members, split the interval where y occurs.
    Outside the range both candidate CDFs coincide.
    """
    assert gap.shape == (x.shape[1] + 1, 2)
    a = np.sort(x, axis=1)
    lft, rgt = a[:, :-1], a[:, 1:]
    mid = np.clip(y[:, None], lft, rgt)
    return (mid - lft) @ gap[1:-1, 0] + (rgt - mid) @ gap[1:-1, 1]


def recover(m, target):
    h = thin(len(target) - 1, m)
    a = np.linalg.lstsq(h, target, rcond=None)[0]
    return a, np.max(np.abs(h @ a - target))


def checks():
    plus, minus = losses(N)
    gap = plus - minus
    for target, minimum in [(gap, 4), (plus, 6), (minus, 6)]:
        for m in range(1, 7):
            _, err = recover(m, target)
            assert (err < 1e-10) == (m >= minimum)
    # Opposite Brier rankings at 3 draws, with exactly the same observation law.
    # An alternating fourth difference changes the gap. A shared atom tunes
    # the midpoint of the two gap expectations to zero.
    a, b = np.zeros(N + 1), np.zeros(N + 1)
    a[[0, 24, 48]] = [0.125, 0.75, 0.125]
    b[[12, 36]] = 0.5
    mid = (a + b) @ gap[:, 0] / 2
    ind = np.argmin(np.sign(mid) * gap[:, 0])
    ratio = mid / (mid - gap[ind, 0])
    for dist in (a, b):
        dist *= 1 - ratio
        dist[ind] += ratio
    np.testing.assert_allclose(a @ thin(N, 3), b @ thin(N, 3), atol=1e-14)
    assert (a @ gap[:, 0]) * (b @ gap[:, 0]) < 0
    print("Brier gaps for identical 3-draw laws", a @ gap[:, 0], b @ gap[:, 0])
    coeff, err = recover(M, gap)
    print("4-draw max residual", err, "4-draw coefficients by count and event", coeff.round(6))
    print(
        "max absolute residuals of individual least-squares projections",
        recover(M, plus)[1],
        recover(M, minus)[1],
    )
    return coeff


def evaluate(d, x, coeff):
    y = d.y.to_numpy()
    a, b = losses(N)
    s, t = losses(M)
    exact = integrate(x, y, a - b)
    naive = integrate(x, y, thin(N, M) @ (s - t))
    unbiased = integrate(x, y, thin(N, M) @ coeff)
    np.testing.assert_allclose(unbiased, exact, atol=1e-13)
    draws = []
    for seed in range(20261225, 20261245):
        small = select(d, x, seed)
        draws.append([integrate(small, y, s - t), integrate(small, y, coeff)])
    draws = np.array(draws)
    print(
        "CRPS gap (sharper minus wider) in C | exact50 expected_naive4 one_naive4 one_corrected4 SD_naive4 SD_corrected4"
    )
    for key, idx in [("all", d.index), *d.groupby("group").groups.items()]:
        values = draws[:, :, idx].mean(-1)
        print(
            key,
            np.r_[exact[idx].mean(), naive[idx].mean(), values[0], values.std(0, ddof=1)].round(6),
        )


if __name__ == "__main__":
    coef = checks()
    for _name, d, x, _z in splits():
        evaluate(d, x, coef)

"""Smoke and brute-force checks of the physical and scheduling calculations."""

from itertools import product

import numpy as np
from decisions import benefits, best, period_peak, summarize, w, write
from study import acute, cohorts


def check():
    rng = np.random.default_rng(413)
    x = rng.uniform(size=(100, 48))
    x[0] = 1
    x[1] = 0
    x[2, [0, 47]] = 3
    x[3, 40:] = 4
    for rate in [0.05, 0.10, 0.20]:
        for shift in [True, False]:
            matrix = benefits(x, rate, shift)
            for i in range(41):
                in_window = (np.arange(48) >= i) & (np.arange(48) < i + 8)
                replay = x.copy()
                replay[:, in_window] *= 1 - rate
                if shift:
                    replay[:, ~in_window] += rate * x[:, in_window].sum(1, keepdims=True) / 40
                    np.testing.assert_allclose(x.sum(1), replay.sum(1))
                np.testing.assert_allclose(matrix[:, i], x.max(1) - replay.max(1), atol=1.0e-12)
    sub = w.panel()[2]
    sub = sub[sub.j.isin(acute)]
    tiny = sub[sub.j == sub.iloc[0].j].iloc[:3]
    tie = np.zeros((3, 41))
    tie[:, [0, 16, 40]] = 1 / 3
    value = period_peak(tiny, x[[2, 3, 7]], {"z": tie})[0, 0, 0]
    reduced = x[[2, 3, 7]].max(1)[:, None] - benefits(x[[2, 3, 7]])
    np.testing.assert_allclose(
        value,
        4 - np.mean([reduced[np.arange(3), ix].max() for ix in product([0, 16, 40], repeat=3)]),
        atol=1.0e-12,
    )
    x = w.y[sub.d, sub.j] * 2
    pk = x.max(1)
    strict = x > pk[:, None] * 0.9 + 1e-8
    length = 48 - strict.argmax(1) - strict[:, ::-1].argmax(1)
    minhours = strict.sum(1) / 2
    full = length <= 8
    np.testing.assert_array_equal(full, benefits(x).max(1) >= pk * 0.1 - 1.0e-8)
    np.testing.assert_allclose(best(benefits(x)).sum(1), 1)
    rows = []
    for group, take in cohorts(sub.j.to_numpy()).items():
        for hours in (2, 4, 6, 8):
            for rule, metric in [("continuous", length / 2), ("disconnected", minhours)]:
                ok = metric <= hours
                rows.append(
                    dict(
                        group=group,
                        hours=hours,
                        rule=rule,
                        n=take.sum(),
                        feasible=ok[take].sum(),
                        pooled=100 * ok[take].mean(),
                        equal_site=summarize(sub, take, 100 * ok)[0],
                    )
                )
    write("feasibility", rows)


if __name__ == "__main__":
    check()

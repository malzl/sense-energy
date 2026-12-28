"""Descriptive per panel diagnostics for marginal and accumulated forecast spread."""

import sys

import numpy as np
from duration_data import PUBLIC, public, weekly


def score(x, y):
    # x is case, member, horizon. The CRPS-optimal rescaling here uses
    # verifying observations. Only for descriptive analysis.
    n = x.shape[1]
    center = x.mean(1)
    target = y - center
    dev = x - center[:, None, :]
    gap = np.sum(np.sort(dev, axis=1) * (2 * np.arange(n) + 1 - n)[None, :, None]) / (n * n)

    def derivative(a):
        return np.mean(np.sign(a * dev - target[:, None, :]) * dev, axis=1).sum() - gap

    lo, hi = 0.0, 5.0
    for _ in range(13):
        mid = (lo + hi) / 2
        if derivative(mid) < 0:
            lo = mid
        else:
            hi = mid
    low = (x < y[:, None, :]).sum(1) / (n + 1)
    high = ((x <= y[:, None, :]).sum(1) + 1) / (n + 1)
    cover = np.maximum(np.minimum(high, 0.9) - np.maximum(low, 0.1), 0) / (high - low)
    return 100 * cover.mean(), (lo + hi) / 2


def report(name, x, y):
    point = score(x, y)
    avg = score(x.mean(2, keepdims=True), y.mean(1, keepdims=True))
    delta = score(np.diff(x, axis=2), np.diff(y, axis=1))
    print(
        name, len(y), y.shape[1], *(f"{value:.3f}" for value in (*point, *avg, *delta)), flush=True
    )


if __name__ == "__main__":
    print(
        "task n length coverage_point width_point coverage_full width_full coverage_step width_step"
    )
    if "--weather" in sys.argv:
        from weather_paths import panels

        for name, x, y, _, _ in panels():
            report(name, x, y)
    else:
        for name, _, x, y in public():
            report(name, x, y)
        for t in (*PUBLIC, "sites"):
            for model in ("Chronos2-history", "PathFM"):
                for period in ("train", "test"):
                    x, y, _, _ = weekly(t, period, model)
                    report(f"{t}-{model}-{period}", x, y)

"""How much of a learned quantile adjustment is useful?

Measure the one-sided derivative at the original forecast, along the update
proposed by spread_matched. Use the exact pinball identity, including ties.
This is a diagnostic on later labels. It trains no step size on those labels.
"""

import sys

import numpy as np
from spread_matched import estimate
from spread_validation import TAU, centered, pinball, power, public, weather


def audit(error, move):
    correct = ((error > 0) & (move > 0)) | ((error < 0) & (move < 0))
    # A tie with a nonzero step incurs loss immediately.
    below = (error < 0) | ((error == 0) & (move > 0))
    slope = (2 * move * (TAU - below)).mean()
    before = pinball(error).mean()
    assert before > 0
    crossing = np.where(correct, 2 * np.maximum(abs(move) - abs(error), 0), 0).mean()
    gain = before - pinball(error - move).mean()
    np.testing.assert_allclose(slope - crossing, gain, atol=1e-10 * before)
    if slope <= 0:
        step = 0.0
    else:
        inside = correct & (abs(error) < abs(move))
        fractions = abs(error[inside] / move[inside])
        order = np.argsort(fractions)
        change = np.cumsum(2 * abs(move[inside])[order]) / move.size
        idx = np.searchsorted(change, slope)
        step = 1.0 if idx == len(order) else fractions[order[idx]]
    best = before - pinball(error - step * move).mean()
    half = before - pinball(error - 0.5 * move).mean()
    assert best + 1e-9 * before >= max(gain, half, 0)
    return [100 * v / before for v in (slope, crossing, gain, half, best)] + [step]


def check():
    rng = np.random.default_rng(42)
    for _ in range(50):
        error = rng.integers(-2, 3, size=(5, 9)).astype(float)
        move = rng.integers(-5, 6, size=error.shape).astype(float)
        _, _, _, _, best, _ = audit(error, move)
        # All possible knots in [0,1] are on the grid with denominator 60.
        loss = pinball(error - np.linspace(0, 1, 61)[:, None, None] * move).mean((1, 2))
        np.testing.assert_allclose(best, 100 * (1 - loss.min() / loss[0]), atol=1e-10)


def compare(domain, model, name, train, test):
    q, y, unit, _, end = train
    r, t, labels, date, _ = test
    assert end.max() < date.min()
    raw, resid = centered(r, t)
    move = estimate(q, y, unit, r, labels, "update") - raw
    vals = audit(resid[:, :, None] - raw, move)
    print(domain, model, name, len(t), *(f"{v:.6f}" for v in vals), flush=True)


if __name__ == "__main__":
    check()
    print("domain model task n slope crossings update half best fraction")
    (public if "--fev" in sys.argv else weather if "--weather" in sys.argv else power)(compare)

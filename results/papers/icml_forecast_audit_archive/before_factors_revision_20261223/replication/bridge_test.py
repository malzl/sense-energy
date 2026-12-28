"""Independent finite checks for the pooled score identity and its clipped version."""

from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from bridge import predict
from diagnosis import distance


def test_reweighting_explicit_replication():
    rng = np.random.default_rng(411)
    for n in (1, 7, 23):
        losses = rng.uniform(0.03, 12, size=(n, 2, 2))
        assigned = rng.integers(0, 2, size=n)
        early = losses[np.arange(n), assigned]
        late = losses[np.arange(n), 1 - assigned]
        cells = np.r_[early.mean(0), late.mean(0)]
        for k in range(11):
            a, b = np.concatenate([early] * k + [late] * (10 - k)).mean(0)
            p = predict(cells, k * 10)
            np.testing.assert_allclose(p["predicted"], 100 * (1 - b / a), atol=1.0e-10)
            np.testing.assert_allclose(
                p["score_shift"],
                (cells[0] - cells[1] + cells[2] - cells[3]) / 2 - a + b,
                atol=1.0e-10,
            )


def test_reference_clipped_slope():
    for x in product(range(-2, 3), repeat=4):
        x = np.array(x)
        for c in (0, 1, 2):
            for b in (0, 0.5, 1, 1.5, 2, 3):
                q = np.clip(x, -b, b).sum() - c * b
                assert q <= distance(x, c) + 1.0e-12
                if distance(x, c) == 0:
                    assert q <= 0


def test_assigned_average_under_interference():
    # An arbitrary contrast at every pair for each possible global sign vector.
    rng = np.random.default_rng(317)
    n = 5
    draws = {z: rng.standard_normal(n) for z in product((-1, 1), repeat=n)}
    g = np.mean([np.dot(z, values) / n for z, values in draws.items()])
    diffs = []
    for i in range(n):
        diffs.extend(
            (draws[z][i] - draws[z[:i] + (-1,) + z[i + 1 :]][i]) / 2 for z in draws if z[i] == 1
        )
    np.testing.assert_allclose(g, np.mean(diffs))


def test_switches_and_prediction_errors():
    d = pd.read_csv(Path(__file__).parent / "tables" / "mix.csv")
    v = d.query("epoch==16 and share!=50")
    assert len(v) == 8
    assert (v.predicted * v.reused > 0).all() and (v["shift"] * v.distortion > 0).all()
    switch = v.query("share==70")
    assert len(switch) == 2
    assert (switch.reused14_hi < 0).all() and (switch.withheld14_lo > 0).all()
    assert abs(abs(v.error).mean() - 3.033) < 0.001
    assert abs(abs(v.distortion).mean() - 12.455) < 0.001
    bal = d.query("epoch==16 and share==50")
    assert (bal.distortion14_lo < 0).all() and (bal.distortion14_hi > 0).all()

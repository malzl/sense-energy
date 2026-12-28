"""Audit the TTM scale runs from stored losses. No model or raw readings required.

A tie counts as an error in the reported accuracy. The conditional test for
the largest held-out count instead uses only non-ties. Each draw uses one
common set of random signs for every checkpoint in a panel.
"""

from pathlib import Path

import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[4] / "results/experiments/icml_comparison/recall"
EPOCHS = (0, 1, 4, 16, 32, 64)


def lower_bound(wins, n, alpha):
    """Invert the upper tail under dependence on at most m assignment bits."""
    m = np.arange(n + 1)
    tails = binom.sf(wins - m - 1, n - m, 0.5)
    assert np.min(np.diff(tails)) >= -1e-12
    return int(np.searchsorted(tails, alpha, side="right"))


def controls(blind, hidden):
    """Conditional randomisation of unused assignments for a fixed score matrix."""
    counts = (blind != 0).sum(axis=0)
    hits = ((1 - 2 * hidden) @ blind + counts) / 2
    tail = binom.sf(hits - 1, counts, 0.5)
    critical = np.array(
        [np.searchsorted(-binom.sf(np.arange(n + 1) - 1, n, 0.5), -tail.min()) for n in counts]
    )
    rng = np.random.default_rng(6792)
    draws = 200000
    extreme = 0
    for _ in range(draws // 2000):
        signs = 1 - 2 * rng.integers(0, 2, (2000, len(blind)), dtype="i1")
        simulated = (signs @ blind + counts) / 2
        extreme += np.any(simulated >= critical, axis=1).sum()
    print("Non-ties", counts, "one-sided p across checkpoints", (extreme + 1) / (draws + 1))


def audit(panel):
    with np.load(ROOT / f"ttm_{panel}_342_scale_random.npz") as f:
        data = {k: f[k] for k in f}
    bit, mask = data["bit"], data["train"]
    with np.load(ROOT / f"ttm_register_{panel}_342_scale.npz") as f:
        np.testing.assert_array_equal(bit, f["bit"])
    assert np.all(np.diff(data["day"], axis=1) == 14)
    assert len(bit) == (890 if panel == "sense" else 1200)
    train = np.zeros(len(bit), dtype=bool)
    train[np.random.default_rng([342, 40268]).permutation(len(bit))[: round(0.8 * len(bit))]] = True
    assert np.array_equal(train, mask) and np.array_equal(data["tagged"], mask)
    n = mask.sum()
    print(panel, "pairs", n, "held out", len(bit) - n)
    blind = []
    for epoch in EPOCHS:
        loss = data[f"cr_{epoch}"]
        assert np.isfinite(loss).all() and (loss >= 0).all()
        assert np.array_equal(loss, data[f"ma_{epoch}"])
        a = (loss[:, 0, 0] + loss[:, 1, 1]) / 2
        b = (loss[:, 1, 0] + loss[:, 0, 1]) / 2
        blind.append(np.sign(b[~mask] - a[~mask]))
        assigned = np.where(bit == 0, a, b)
        alternate = np.where(bit == 0, b, a)
        wins = assigned < alternate
        w = wins[mask].sum()
        print(
            epoch,
            "decoded",
            w,
            wins[~mask].sum(),
            "assigned/alternative",
            np.round([assigned[mask].mean(), alternate[mask].mean()], 5),
            "one-sided p",
            binom.sf(w - 1, n, 0.5),
            "lower 95% m",
            lower_bound(w, n, 0.05),
        )
    controls(np.stack(blind, axis=1), bit[~mask])


if __name__ == "__main__":
    for panel in ("sense", "uci"):
        audit(panel)

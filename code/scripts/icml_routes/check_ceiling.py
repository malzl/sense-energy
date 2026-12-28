"""Verify the other screen's bounded grid and remove its bounds on public tasks.

Run on CPU from the repository root. Read only the saved FEV cases. The
task-wise and lead-wise optima on later outcomes are descriptive only.
"""

import numpy as np
import pandas as pd
from spread_validation import TAU, centered, pinball, public

GRID = np.geomspace(0.4, 2.5, 61)


def fit(z, e, tau):
    """Exact minimiser over nonnegative factors for one side of the median."""
    i = z != 0
    if not i.any():
        return 1.0
    x = z[i]
    target = np.broadcast_to(e[..., None], z.shape)[i]
    levels = np.broadcast_to(tau, z.shape)[i]
    # Each nonconstant term changes slope at target / x by 2 * abs(x).
    # At minus infinity its slope is -2 times the corresponding weight below.
    knots = target / x
    order = np.argsort(knots)
    weights = np.abs(x)
    threshold = weights @ np.where(x > 0, levels, 1 - levels)
    k = np.searchsorted(np.cumsum(weights[order]), threshold)
    return max(0.0, knots[order[k]])


def score(z, e, factor, levels):
    r = e[..., None] - z * factor
    return 2 * np.maximum(levels * r, (levels - 1) * r).sum()


def check():
    rng = np.random.default_rng(42)
    for _ in range(40):
        x = rng.integers(-4, 5, (8, 3, 4))
        y = rng.integers(-5, 6, (8, 3))
        tau = TAU[:4]
        # All positive knots on the grid with denominator 12.
        value = score(x, y, fit(x, y, tau), tau)
        expected = min(score(x, y, g, tau) for g in np.arange(61) / 12)
        np.testing.assert_allclose(value, expected)
    assert fit(x * 0, y, tau) == 1


def pairs(z, e, levels):
    return np.array([fit(z[:, j], e[:, j], levels) for j in range(e.shape[1])])[None, :, None]


def main():
    check()
    rows = []

    def compare(domain, model, name, train, test):
        assert domain == "FEV" and train[4].max() < test[3].min()
        z0, e0 = centered(*train[:2])
        z, e = centered(*test[:2])
        base = pinball(e[:, :, None] - z).sum()
        gains = dict.fromkeys(["grid", "task", "lead", "earlier_task", "earlier_lead"], 0.0)
        for side in [slice(0, 4), slice(5, 9)]:
            x0, x, tau = z0[..., side], z[..., side], TAU[side]
            start = score(x, e, 1.0, tau)
            grid_min = min(score(x, e, g, tau) for g in GRID)
            gains["grid"] += 100 * (start - grid_min) / base
            factors = {
                "task": fit(x, e, tau),
                "lead": pairs(x, e, tau),
                "earlier_task": fit(x0, e0, tau),
                "earlier_lead": pairs(x0, e0, tau),
            }
            for label, factor in factors.items():
                gains[label] += 100 * (start - score(x, e, factor, tau)) / base
        assert gains["lead"] + 1e-8 >= max(gains.values())
        assert gains["task"] + 1e-8 >= max(gains["grid"], gains["earlier_task"])
        rows.append(dict(model=model, name=name, cases=len(e), **gains))

    public(compare)
    data = pd.DataFrame(rows)
    assert not data.duplicated(["model", "name"]).any()
    for model, subset in data.groupby("model"):
        assert len(subset) == 30 and subset.cases.sum() == 963
        print(model, "30 tasks. Percent loss reduction vs unchanged.")
        values = subset.drop(columns=["model", "name", "cases"])
        print(values.agg(["mean", "median"]).round(4).to_string())
        print("Wins", (values > 1e-8).sum().to_dict())
        print(
            "Top four share of summed task optimum",
            round(subset.task.nlargest(4).sum() / subset.task.sum(), 4),
        )
        print(
            "Median excluding cumulative UK COVID",
            round(subset.loc[~subset.name.str.contains("cumulative"), "task"].median(), 4),
        )


if __name__ == "__main__":
    main()

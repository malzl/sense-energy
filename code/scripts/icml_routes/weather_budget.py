"""Exact random-member replay for paired runs. Contains ECMWF open data.

A separate choice for each binary event. Measures access to archived member
values. There is no assumption of independent weather simulations.
"""

from functools import cache
from math import comb

import numpy as np
from weather_updates import interval, splits

N = 50
THRESHOLDS = np.array([5.0, 10.0, 15.0, 20.0])
PILOT = 5


@cache
def thin(n, m):
    """Row k gives P(j positives in m draws | k of n positive)."""
    return np.array(
        [[comb(k, j) * comb(n - k, m - j) / comb(n, m) for j in range(m + 1)] for k in range(n + 1)]
    )


def events(d, x, z):
    return (
        (x[:, :, None] > THRESHOLDS).sum(1),
        (z[:, :, None] > THRESHOLDS).sum(1),
        (d.y.to_numpy()[:, None] > THRESHOLDS).astype(int),
    )


def fit_laws(d, x, z):
    k, future, y = events(d, x, z)
    laws = {}
    for group, g in d.groupby("group"):
        idx = g.index
        law = np.zeros((N + 1, N + 1, 2))
        np.add.at(law, (k[idx], future[idx], y[idx]), 1)
        laws[group] = law / law.sum()
    return laws


def losses(law, a, b, pilot):
    """Unnormalised scores by pilot count i, full counts k,l, outcome y.

    Given total observed current successes s in a members, pilot count is
    hypergeometric from (a,s). Thus posterior given s and future count t
    needs no correction for the allocation selected using just that pilot.
    """
    now, later, bridge = thin(N, a), thin(N, b), thin(a, pilot)
    np.testing.assert_allclose(now @ bridge, thin(N, pilot), atol=1e-13)
    mass = now.T @ law.sum(2) @ later
    pos = now.T @ law[:, :, 1] @ later
    forecast = np.divide(pos, mass, out=np.full_like(pos, 0.5), where=mass > 0)
    # Integrate over s and t with the conditional pilot weights.
    out = np.stack(
        [
            (now[None, :, :] * bridge.T[:, None, :]) @ ((forecast - y) ** 2) @ later.T
            for y in range(2)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(
        np.sum(out * law), np.sum(mass * forecast * (1 - forecast)), atol=1e-13
    )
    return out


def evaluate(laws, d, x, z, total):
    k, future, y = events(d, x, z)
    n = len(d)
    m = PILOT
    alloc = np.arange(m, total + 1)
    fixed = np.zeros((n, total + 1))
    by_pilot = np.zeros((n, m + 1, len(alloc)))
    train_loss = np.zeros_like(by_pilot)
    probability = np.zeros((n, m + 1))
    for group, g in d.groupby("group"):
        idx = g.index
        law = laws[group]
        keys = k[idx], future[idx], y[idx]
        for a in range(total + 1):
            partial = losses(law, a, total - a, m if a >= m else 0)
            sample = partial[(slice(None), *keys)].mean(2).T
            fixed[idx, a] = sample.sum(1)
            if a >= m:
                by_pilot[idx, :, a - m] = sample
                train_loss[idx, :, a - m] = np.sum(partial * law, axis=(1, 2, 3))
        probability[idx] = thin(N, m)[k[idx]].mean(1)
        support = thin(N, m).T @ law.sum((1, 2))
        assert np.all(support > 0)
        train_loss[idx] /= support[:, None]
    np.testing.assert_allclose(probability.sum(1), 1)
    np.testing.assert_allclose(fixed[:, m:], by_pilot.sum(1))
    print("B", total, "fixed Brier in ascending order of current count", fixed.mean(0).round(7))
    print(
        "Initial votes",
        m,
        "share of nonunanimous draws",
        round(probability[:, 1:-1].sum(1).mean(), 5),
    )
    # For each event, decide after observing m members from the current run.
    # All choices pay a fee once if they use any next-run members.
    for cost in [0.0, 0.001, 0.005, 0.01, 0.02, 0.05]:
        fee = (alloc < total) * cost
        choice = np.argmin(train_loss + fee, axis=-1)
        paired = np.take_along_axis(by_pilot, choice[:, :, None], axis=-1).sum((1, 2))
        wait = (probability * (choice < len(alloc) - 1)).sum(1)
        risk = paired + cost * wait
        split_votes = (
            by_pilot[:, [0, -1], -1].sum(1)
            + by_pilot[:, 1:-1, 0].sum(1)
            + cost * probability[:, 1:-1].sum(1)
        )
        best = (fixed.mean(0) + (np.arange(total + 1) < total) * cost).argmin()
        best_score = fixed[:, best] + cost * (best < total)
        print(
            f"fee {cost:.3f} waiting {wait.mean():.4f} Brier {paired.mean():.7f} total {risk.mean():.7f} fixed {best}/{total - best} {best_score.mean():.7f} split-vote {split_votes.mean():.7f}"
        )
        print(
            "  gain vs hindsight fixed",
            interval(d, best_score, risk),
            "vs split-vote",
            interval(d, split_votes, risk),
        )


if __name__ == "__main__":
    for name, d, x, z in splits():
        if name == "fit":
            model = fit_laws(d, x, z)
        else:
            for budget in (10, 20):
                evaluate(model, d, x, z, budget)

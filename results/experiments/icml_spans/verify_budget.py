"""Small independent checks on the joint decision. No observational data required."""

from itertools import combinations, product

import numpy as np
import pandas as pd
from budget import evaluate, previous_duration, reductions, summaries
from peak_spans import T, soft_targets
from scipy.integrate import quad
from score import summarize


def joint_example():
    """Both cases schedule 40 kWh, with complete delivery for every profile."""
    assert T == 48
    profiles = [[], []]
    for a, b, c in product(range(2), repeat=3):
        y = np.full(48, 80.0)
        y[[0, 23, 24 + 3 * b, -1]] = 80 + 18 * a, 100, 98, 80 + 18 * c
        profiles[(a + b + c) % 2].append(y)
    even, odd = map(np.array, profiles)
    # The two longest contiguous subprofiles imply the claim for shorter ones.
    for idx in [slice(1, None), slice(None, -1), *map(list, combinations(range(48), 2))]:
        assert sorted(map(tuple, even[:, idx])) == sorted(map(tuple, odd[:, idx]))
    assert sorted(map(tuple, np.sort(even))) == sorted(map(tuple, np.sort(odd)))
    for pop, expected in zip((even, odd), ((6.5, 4), (2, 4)), strict=True):
        assert (pop.argmax(1) == 23).all() and (pop.max(1) == 100).all()
        pairs = reductions(pop / 100)
        best = [val.mean(0).max() for val in pairs]
        np.testing.assert_allclose(best, expected, atol=1e-12)
        for k, d, values in zip((4, 8), (20, 10), pairs, strict=True):
            for i in range(49 - k):
                changed = pop.copy()
                changed[:, i : i + k] -= d
                np.testing.assert_allclose(100 - changed.max(1), values[:, i], atol=1e-12)
                assert np.all((pop - changed).sum(1) * 0.5 == 40)
        scored = evaluate([np.broadcast_to(z.mean(0), z.shape) for z in pairs], pairs)
        np.testing.assert_allclose(scored["joint_5"].mean(), max(0, max(expected) - 5))


def boundary():
    # Identical grids of expectations with different point probabilities.
    spikes = np.zeros((3, 48))
    spikes[:, 23] = [0.075, 0.05, 0.10]
    labels = soft_targets(spikes)
    np.testing.assert_allclose(labels[0], labels[1:].mean(0), atol=1e-6)
    assert (spikes[0] >= 0.10).sum() == 0 and (spikes[1:] >= 0.10).sum() == 1


def fees():
    rng = np.random.default_rng(413)
    prices = [rng.uniform(0, d, (50, k)) for d, k in [(20, 45), (10, 41)]]
    rewards = [rng.uniform(0, d, (50, k)) for d, k in [(20, 45), (10, 41)]]
    prices[0][:3] = 0
    prices[1][:3] = 0
    prices[0][1, :2] = prices[1][1, 0] = 5
    prices[0][2, :3] = prices[1][2, 0] = 10
    scores = evaluate(prices, rewards)
    assert scores["decline_5"][1] == 100 and scores["short_5"][2] == 75
    for i in range(50):
        p, r = [np.r_[a[i], b[i]] for a, b in (prices, rewards)]
        v = p.max()
        selected = r[p == v].mean()
        for c in (0, 5, 10, 15, 20):
            action = np.argmax(np.r_[0, p - c])
            actual = 0 if action == 0 else selected - c
            np.testing.assert_allclose(scores[f"joint_{c}"][i], actual, atol=1e-12)
        net = (
            quad(lambda c, v=v, selected=selected: selected - c if v > c else 0, 0, 20, points=[v])[
                0
            ]
            / 20
        )
        np.testing.assert_allclose(scores["joint"][i], net, atol=1e-12)
        # Numerical integration over two prices, split at each change of action.
        a, b = [v[i].max() for v in prices]
        x, y = [z[i, v[i] == v[i].max()].mean() for z, v in zip(rewards, prices, strict=True)]

        def integral(c, a=a, b=b, x=x, y=y):
            def gain(d):
                j = np.argmax([0, a - c, b - d])
                return [0, x - c, y - d][j]

            return quad(gain, 0, 20, points=[b - max(0, a - c)])[0]

        both = quad(integral, 0, 20, points=[a, a - b])[0] / 400
        np.testing.assert_allclose(scores["independent_costs"][i], both, atol=1e-11)


def time_checks():
    # Rows are deliberately out of date order. No date t-1 or other site may
    # affect which duration we use as the past-performance comparator.
    rng = np.random.default_rng(42)
    meta = pd.DataFrame(dict(j=np.repeat([0, 1, 2], 15), day=np.tile(np.arange(15), 3)))
    meta = meta.sample(frac=1, random_state=1).reset_index(drop=True)
    meta["b"] = meta.day // 5
    meta["cluster"] = meta.j // 2
    sim = {}
    for method in ["nested_mix", "history"]:
        p, r = [
            [rng.uniform(0, d, (len(meta), n)) for d, n in ((20, 45), (10, 41))] for _ in range(2)
        ]
        sim[method] = evaluate(p, r)
    previous_duration(meta, sim)
    for result in sim.values():
        day, j = meta.day.to_numpy(), meta.j.to_numpy()
        for i in range(len(meta)):
            use = (j == j[i]) & (day <= day[i] - 2)
            for suffix in ("", "_0", "_5"):
                two, four = [result[k + suffix] for k in ("two", "four")]
                diff = two[use].sum() - four[use].sum()
                expected = two[i] if diff > 0 else four[i] if diff < 0 else (two[i] + four[i]) / 2
                np.testing.assert_allclose(
                    result["gain_previous" + suffix][i],
                    result["joint" + suffix][i] - expected,
                    atol=1e-12,
                )
    out = summaries(meta, sim, True)
    direct = summarize(meta, {name: {"joint": values["joint"]} for name, values in sim.items()})
    row = out[(out.method == "history") & (out.metric == "joint")].iloc[0]
    other = direct[(direct.ref == "history") & (direct.method == "nested_mix")].iloc[0]
    np.testing.assert_allclose(
        [row.difference, row.low, row.high], [other["diff"], other.low, other.high], atol=1e-12
    )


if __name__ == "__main__":
    joint_example()
    boundary()
    fees()
    time_checks()
    print(
        "Verified the two durations, local laws, grid example, ties, cost integrals, date cutoffs and paired intervals."
    )

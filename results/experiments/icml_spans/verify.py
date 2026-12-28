"""Exact finite counterexamples and numerical checks. Tiny tests can run without hospital observations."""

from itertools import combinations, product

import numpy as np


def value(y, k, d):
    y = np.asarray(y, dtype=float)
    mask = np.arange(y.shape[1])[None, :] - np.arange(y.shape[1] - k + 1)[:, None]
    return y.max(axis=1, keepdims=True) - np.maximum(
        y[:, None, :] - d * ((mask >= 0) & (mask < k)), 0
    ).max(2)


def distribution(z):
    return sorted(tuple(x) for x in z)


def examples():
    # All individual masked max distributions, plus the joint law of peak and time.
    x = np.array([[11, 9], [12, 10], [10, 11], [9, 12]])
    y = x[:, ::-1]
    for width in [1, 2]:
        for sel in combinations(range(2), width):
            assert sorted(x[:, sel].max(1)) == sorted(y[:, sel].max(1))
    assert distribution(np.c_[x.max(1), x.argmax(1)]) == distribution(np.c_[y.max(1), y.argmax(1)])
    np.testing.assert_array_equal(np.cov(x.T), np.cov(y.T))
    np.testing.assert_array_equal(value(x, 1, 2).mean(0), [1.0, 0.75])
    np.testing.assert_array_equal(value(y, 1, 2).mean(0), [0.75, 1.0])
    print(
        "All individual subset maxima agree. Expected relief",
        value(x, 1, 2).mean(0),
        value(y, 1, 2).mean(0),
    )
    worlds = []
    for parity in [0, 1]:
        a = np.array(
            [
                [90 + 9 * i, 90 + 9 * j, 100, 99 - 9 * j, 90 + 9 * k]
                for i, j, k in product([0, 1], repeat=3)
                if (i + j + k) % 2 == parity
            ]
        )
        worlds.append(a)
    for i in range(5):
        for j in range(i + 1, 6):
            if j - i == 5:
                continue
            assert distribution(worlds[0][:, i:j]) == distribution(worlds[1][:, i:j])
    for sel in combinations(range(5), 2):
        assert distribution(worlds[0][:, sel]) == distribution(worlds[1][:, sel])
    assert distribution(np.sort(worlds[0], 1)) == distribution(np.sort(worlds[1], 1))
    for p, w in enumerate(worlds):
        assert (w[:, 2] == 100).all() and (w.argmax(1) == 2).all()
        ans = value(w, 2, 10).mean(0)
        np.testing.assert_array_equal(ans, [[0, 1, 3.25, 0], [0, 3.25, 1, 0]][p])
        print("All proper contiguous segments and pairs agree. Parity", p, "expected relief", ans)

        # The sample mean rule randomises when the two estimated values agree.
        # Enumerate samples exactly, then use the tie probability for arbitrary n.
        v = value(w, 2, 10)[:, 1:3]
        prefer = int(v.mean(0).argmax())
        advantage = v[:, prefer] - v[:, 1 - prefer]
        assert (advantage >= 0).all() and (advantage == 0).mean() == 0.75
        for n in (1, 4, 8):
            idx = np.indices((4,) * n).reshape(n, -1)
            diff = advantage[idx].mean(0)
            regret = advantage.mean() * ((diff < 0).mean() + 0.5 * (diff == 0).mean())
            assert np.isclose(regret, 10 * 9 / 80 * 0.75**n)
        print(
            "Regret as percent of capacity for n=1,8,16",
            [100 * 9 / 80 * 0.75**n for n in (1, 8, 16)],
        )


def test_labels():
    from peak_spans import gap, recover, soft_targets

    rng = np.random.default_rng(413)
    obs = np.vstack(
        [rng.uniform(0, 1, (66, 48)), rng.integers(0, 10, (66, 48)) * 0.05, np.ones((1, 48))]
    )
    targets = soft_targets(obs)
    err = 0
    count = 0
    for k in range(1, 13):
        v = recover(targets, k)
        for band in range(4):
            cap = (band + 1) * 0.05
            ref = value(obs, k, cap)
            err = max(err, np.max(abs(cap * v[:, band, :] - ref)))
            np.testing.assert_allclose(np.minimum(gap(obs, k), cap), ref, atol=1.0e-12)
            count += ref.size
    assert err < 2.0e-7
    print(count, "values verified including flat days, ties and clipping. Max absolute error", err)
    import torch
    from peak_spans import Nested

    torch.manual_seed(99)
    net = Nested(2).double()
    a = torch.randn(5, 2, 48, dtype=torch.float64)
    logz, h = net.distribution(a, False)
    p = net.distribution(a, True)
    np.testing.assert_allclose(
        torch.autograd.grad(logz.sum(), h)[0].numpy(), p.detach().numpy(), atol=1.0e-9
    )
    print("Forward/backward probabilities verified against differentiation of the log normalizer.")


if __name__ == "__main__":
    examples()
    test_labels()

"""Small data-free checks on the two experiments and the statistical comparison."""

from transfer import torch, np, layout, crps, order, schedule, ARMS, assigned, split
from substitution import variations
from seasonal import fit, features
from random_times import draw


def test_time_masks():
    x = torch.arange(399).repeat(49, 1).float()
    off = torch.arange(49)
    for mode in ("lead", "aligned", "clock"):
        h, y = layout(x, off, mode, 16)
        for k in range(49):
            torch.testing.assert_close(h[k, h[k].isfinite()], torch.arange(351 - k).float())
            torch.testing.assert_close(y[k, y[k].isfinite()], torch.arange(351, 367).float())
            assert y[k].isfinite().nonzero()[0].item() == (k if mode == "lead" else 0)
    v = variations(x)
    for t in (v["mask"], v["repeat"]):
        assert torch.equal(t[:, :336], x[:, :336])
        assert torch.equal(t[:, 351:], x[:, 351:])
    assert v["mask"][:, 336:351].isnan().all()
    assert torch.equal(v["repeat"][:, 336:351], x[:, :15])


def test_schedule():
    for n in (1986, 2400):
        times = assigned(n, 1)
        assert np.ptp(np.unique(times, return_counts=True)[1]) <= 1
        for i in range(5):
            a, b, c, seed = split(n, 2, i)
            assert not (a & b).any() and not (b & c).any() and not (c & a).any()
            ids = order(a, seed)
            assert np.array_equal(np.bincount(ids[ids >= 0], minlength=n), 16 * a)
            for s in ARMS:
                k = schedule(ids, seed, s)
                assert k.min() >= 0 and k.max() <= 15
                assert (k == 15).all() == (s == "fixed")
    n = 1000
    folds = np.array_split(np.arange(n), 5)
    b = {k: np.ones(2 * n, dtype=int) for k in [10, 30, 50, 90]}
    plan, _ = draw(folds, 1, b[10], b)
    assert np.array_equal(np.unique(plan["random"]), np.arange(336, 352))


def test_discrete_crps():
    gen = torch.Generator().manual_seed(9201)
    q = torch.randn(11, 9, 48, generator=gen)
    y = torch.randn(11, 48, generator=gen)
    a = q.sort(1).values
    w = torch.tensor([0.15] + [0.1] * 7 + [0.15])
    first = ((a - y[:, None]).abs() * w[None, :, None]).sum(1)
    second = 0.5 * (
        (a[:, :, None, :] - a[:, None, :, :]).abs()
        * w[None, None, :, None]
        * w[None, :, None, None]
    ).sum((1, 2))
    torch.testing.assert_close(crps(q, y), (first - second).mean(1), rtol=1.0e-6, atol=2.0e-6)


def test_seasonal_future():
    days = np.arange(200)
    x = np.random.default_rng(1285).normal(size=(200, 399))
    for k in (336, 351):
        y = x.copy()
        y[149, 351:] += 145
        y[150, k:] -= 700
        y[151:] += 999
        assert np.array_equal(features(x, days, k)[150], features(y, days, k)[150])
        np.testing.assert_array_equal(fit(x, days, k)[0][150], fit(y, days, k)[0][150])


if __name__ == "__main__":
    test_time_masks()
    test_schedule()
    test_discrete_crps()
    test_seasonal_future()
    print("All checks passed.")

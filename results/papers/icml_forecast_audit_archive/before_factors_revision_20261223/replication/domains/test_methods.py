"""Arithmetic checks independent of the model fits. Run on CPU."""

from backends import context, tr, torch
from fit import bank
from running import update


def test_forecast_slices_and_exposure():
    # The integer encodes both the row number and the half-hour index.
    x = torch.arange(260 * 399, dtype=torch.float32).reshape(260, 399)
    z = context(x)
    for k, i in enumerate((336, 351)):
        assert z[:, k, : 352 - i].isnan().all()
        assert torch.equal(z[:, k, 352 - i :], x[:, :i])
    train, _, _, seed = tr.split(260, 0, 0)
    fixed = bank(x, train, seed, "fixed")
    both = bank(x, train, seed, "alternate")
    assert torch.equal(fixed[:, :, 352:400], both[:, :, 352:400])
    for arm in [fixed, both]:
        assert torch.equal(arm[:, :, 401].bool(), torch.from_numpy(tr.order(train, seed) >= 0))
        v = arm[arm[:, :, 401] == 1]
        ids = v[:, 352].long() // 399
        assert torch.equal(torch.bincount(ids, minlength=len(x)), torch.tensor(train) * 16)
        m = v[:, 400].long()
        for d in [0, 15]:
            take = m == d
            assert torch.equal(v[take, 352:400], x[ids[take], 351:])
            assert torch.equal(v[take, 1 + d : 352], x[ids[take], : 351 - d])
            assert v[take, : 1 + d].isnan().all()
            cnt = torch.bincount(ids[take], minlength=len(x))
            expected = 8 if arm is both else 16 * int(d == 15)
            assert torch.equal(cnt, torch.tensor(train) * expected)
        assert torch.equal(v[:, 351] + 1 + m, v[:, 352])


def test_crps():
    gen = torch.Generator().manual_seed(774)
    q = torch.randn(11, 9, 48, generator=gen)
    y = torch.randn(11, 48, generator=gen)
    ordered = q.double().sort(1).values
    w = torch.tensor([0.15] + [0.1] * 7 + [0.15], dtype=torch.float64)
    expected = (w[None, :, None] * (ordered - y[:, None]).abs()).sum(1)
    pairs = (
        w[None, :, None, None]
        * w[None, None, :, None]
        * (ordered[:, :, None] - ordered[:, None]).abs()
    ).sum((1, 2))
    torch.testing.assert_close(
        tr.crps(q, y).double(), (expected - pairs / 2).mean(1), rtol=5e-6, atol=5e-6
    )


def test_gradient():
    import timesfm3.util as util

    torch.manual_seed(321)
    x = torch.randn(128, 1, 32, dtype=torch.float64)
    mask = torch.rand_like(x) < 0.2
    n = torch.ones(128, 1, dtype=x.dtype) * 336
    mu = torch.randn_like(n)
    sigma = torch.rand_like(n)
    for k in range(2):
        x.requires_grad_()
        a = util.update_running_stats(n, mu, sigma, x, mask)
        b = update(n, mu, sigma, x, mask)
        for l, r in zip(a, b, strict=True):
            torch.testing.assert_close(l, r, rtol=0, atol=0)
        ref = torch.autograd.grad(sum(y.sum() for y in a[1:]), x)[0]
        g = torch.autograd.grad(sum(y.sum() for y in b[1:]), x)[0]
        assert torch.isfinite(g).all()
        if k == 0:
            torch.testing.assert_close(ref, g, rtol=1e-10, atol=1e-12)
        x = x.detach().zero_()
        mask[:64] = True
        n.zero_()
    assert not torch.isfinite(ref).all()


if __name__ == "__main__":
    test_forecast_slices_and_exposure()
    test_crps()
    test_gradient()
    print(
        "Both input windows, target dates, schedules, CRPS, forward values and gradients checked."
    )

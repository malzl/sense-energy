"""Preserve forecast values for TimesFM 3.0 while defining a zero gradient at zero spread.

The inference helper differentiates a square root of zero on constant
patches. The derivative of the standard deviation is undefined there.
Use zero, a subgradient of the norm of centred values. Use a denominator of
one for empty patches so that an unused branch cannot inject NaNs in backward.
"""

import torch


def root(v):
    constant = v == 0
    return torch.where(constant, 0.0, torch.sqrt(torch.where(constant, 1.0, v)))


def update(n, mu, sigma, x, mask):
    ok = ~mask
    k = ok.float().sum(-1)
    samples = torch.where(ok, x, 0.0)
    avg = samples.sum(-1) / k.clamp_min(1.0)
    variance = torch.where(ok, (x - avg[..., None]) ** 2, 0.0).sum(-1) / k.clamp_min(1.0)
    sd = root(variance)
    count = n + k
    m = (n * mu + avg * k) / count.clamp_min(1.0)
    pooled = n * sigma * sigma + k * sd * sd + n * (mu - m) * (mu - m) + k * (avg - m) * (avg - m)
    return count, m, root(pooled / count.clamp_min(1.0))


def install():
    from timesfm3 import util

    x = torch.randn(32, 1, 32, device="cuda")
    x[:8] = 0.0
    mask = torch.rand_like(x) < 0.1
    mask[:4] = True
    a = torch.zeros_like(x[:, :, 0])
    args = (a, a, a, x, mask)
    with torch.no_grad():
        for r, v in zip(util.update_running_stats(*args), update(*args), strict=True):
            torch.testing.assert_close(r, v, rtol=0, atol=0)
    for fn in [util.update_running_stats, update]:
        y = x.detach().requires_grad_()
        g = torch.autograd.grad(fn(a, a, a, y, mask)[2].sum(), y)[0]
        print(fn.__name__, "constant-patch gradients finite", torch.isfinite(g).all().item())
    assert torch.isfinite(g).all()
    util.update_running_stats = update

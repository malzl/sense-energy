"""A small prior-fitted estimator for one exact sum.

All errors are in signed coordinates (forecast minus actual for the total, reversed
for each child). The sum of the signed errors is always observable at issue.
We fit one permutation-equivariant predictor of the linear correction vector
given short histories of errors. The model sees only synthetic training tasks.
"""

import math
import time
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent


def synthetic(size, n, p, mode="mixed"):
    """Generate a multi-factor Gaussian process with a shared error in the total.
    Optional temporal dependence changes the effective size of a training history.
    """
    b = size

    def rand(*shape):
        return torch.rand(b, *shape)

    def normal(*shape):
        return torch.randn(b, *shape)

    m = p - 1
    # Children. Heterogeneous idiosyncratic error plus two common factors.
    sd = torch.exp((normal(m) * rand(1) * 1.3).clamp(-3, 3))
    strength = rand(1) * 0.92
    phase = rand(1) * math.pi * torch.where(rand(1) < 0.5, 1.0, 0.12)
    ang = normal(m) * phase
    factors = sd * strength
    leaf = torch.cat(
        [
            torch.diag_embed(sd * (1 - strength**2).sqrt()),
            (factors * torch.cos(ang)).unsqueeze(-1),
            (factors * torch.sin(ang)).unsqueeze(-1),
        ],
        -1,
    )
    shared = leaf.sum(1)
    # The direct total can share most or very little of the error of the sum.
    lam = rand(1) * 1.65 - 0.25
    ratio = torch.exp(rand(1) * 4.6 - 3.0)
    regime = rand(1)
    lam = torch.where(regime < 0.23, 1.0, torch.where(regime > 0.83, 0.0, lam))
    if mode == "independent":
        lam = lam * 0
    if mode == "common":
        lam = lam * 0 + 1
    parent = lam * shared
    parent_sd = shared.norm(dim=1, keepdim=True) * ratio
    load = torch.cat(
        [torch.cat([parent, parent_sd], -1)[:, None, :], torch.nn.functional.pad(-leaf, (0, 1))], 1
    )
    # Exact oracle for this prior draw, including arbitrary signed weights.
    delta = load.sum(1, keepdim=True)
    var = load.square().sum(-1)
    vd = delta.square().sum(-1)
    target = (load * delta).sum(-1) / vd
    raw = normal(n, p + 2)
    if mode == "mixed":
        # Stationary AR(1) histories, including independent trials.
        rho = torch.where(rand(1) < 0.48, 0.0, rand(1) * 0.95)
        t = torch.arange(n)
        R = rho.unsqueeze(2) ** ((t[:, None] - t[None, :]).abs())
        raw = torch.linalg.cholesky(R) @ raw
    u = raw @ load.transpose(1, 2)
    return u, target, vd / var


def features(u):
    b, n, p = u.shape
    sd = u.square().mean(1).sqrt()
    tot = sd.norm(dim=1, keepdim=True).clamp(min=1e-18)
    L = (sd / tot).clamp(min=1e-9)
    z = u / tot.unsqueeze(1)
    d = z.sum(-1, keepdim=True)
    D = d.square().mean(1).sqrt().clamp(min=1e-9)
    x = z / L.unsqueeze(1)
    t = d / D.unsqueeze(1)
    r = (x * t).mean(1)
    prior = L.square()
    role = torch.zeros_like(L)
    role[:, 0] = 1.0

    def tile(y):
        return y.expand_as(L)

    lag = (x[:, 1:] * x[:, :-1]).mean(1)
    obs = torch.stack(
        [
            role,
            L,
            (L.log() / 3).clamp(-3, 3),
            prior,
            r,
            r * math.sqrt(n) * 0.33,
            (x * x[:, :, :1]).mean(1),
            lag,
            x.mean(1).abs(),
            tile((D.log() / 3).clamp(-3, 3)),
            tile((t[:, 1:] * t[:, :-1]).mean(1)),
            tile(t.mean(1).abs()),
            tile(L[:, :1]),
            L * 0 + math.log(n) / 4,
            L * 0 + math.log(p) / 4,
            (x.square() * t.square()).mean(1).sqrt() * 0.5,
        ],
        -1,
    )
    return obs, L, D, r


class Model(nn.Module):
    """Attention over node summaries of forecast errors. No node IDs or positional codes."""

    def __init__(self):
        super().__init__()
        h = 32
        self.inc = nn.Sequential(nn.Linear(16, h), nn.SiLU(), nn.Linear(h, h))
        self.attn = nn.MultiheadAttention(h, 2, batch_first=True, dropout=0.0)
        self.out = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, 2))

    def forward(self, u):
        obs, L, D, r = features(u)
        z = self.inc(obs)
        a, _ = self.attn(z, z, z, need_weights=False)
        gate, offset = self.out(torch.cat([z, a], -1)).unbind(-1)
        # Interpolate covariance estimates in units of correlation, allow a residual
        # and project onto sum(weights)=1. Signed weights are permitted.
        prob = gate.sigmoid()
        c = prob * (r - L * D) + offset
        w = L.square() + c * (L / D)
        w = w + L.square() * (1 - w.sum(1, keepdim=True))
        good = (D > 1e-6) & (L.square().sum(1, keepdim=True) > 0.9)
        return torch.where(good, w, torch.full_like(w, 1 / u.shape[-1]))


def train(seed, steps=1600, batch=128):
    torch.manual_seed(seed)
    net = Model()
    optim = torch.optim.AdamW(net.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=steps, eta_min=0.00012)
    start = time.monotonic()
    for i in range(steps):
        p = [3, 4, 5, 7, 9, 12, 17, 24, 33, 49][int(torch.randint(10, ()).item())]
        n = [4, 8, 16, 32][int(torch.randint(4, ()).item())]
        u, b, rel = synthetic(batch, n, p)
        w = net(u)
        err = ((w - b) ** 2) * rel
        loss = (err[:, 0].mean() + err[:, 1:].mean()) * 0.5
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        optim.step()
        sched.step()
        if (i + 1) % 400 == 0:
            print(
                seed, i + 1, round(time.monotonic() - start, 1), round(loss.item(), 5), flush=True
            )
    net.eval()
    with torch.no_grad():
        u, _, _ = synthetic(batch, 16, 9)
        idx = torch.cat([torch.tensor([0]), torch.randperm(8) + 1])
        w = net(u)
        torch.testing.assert_close(net(u[:, :, idx]), w[:, idx], atol=5.0e-5, rtol=1.0e-4)
        torch.testing.assert_close(net(u * 7.0), w, atol=5.0e-5, rtol=1.0e-4)
        torch.testing.assert_close(w.sum(-1), torch.ones(batch), atol=2.0e-5, rtol=1.0e-5)
    torch.save(net.state_dict(), HERE / f"prior_{seed}.pt")


if __name__ == "__main__":
    torch.set_num_threads(3)
    for seed in [17, 23, 41]:
        train(seed)

"""Learn diagonal regularisation for a coherent projection under a synthetic prior.
The loss integrates future Gaussian errors exactly conditional on the generating task.
"""

import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
SEEDS = (101, 213, 519)


def scheme(m, r, s):
    # m leaves, r contiguous groups, s additional overlapping subsets and a grand total
    G = torch.cat(
        [torch.from_numpy(a) for a in [np.eye(r)[np.arange(m) * r // m].T, np.ones((1, m))]]
    ).float()
    if s:
        extra = (torch.rand(s, m) < torch.rand(s, 1) * 0.65 + 0.15).float()
        extra[:, 0] = 1.0
        G = torch.cat([G, extra])
    return G


def synthetic(G, n, b):
    # Correlated cross-sectional errors. Their stationary marginal covariance is LL'.
    q, m = G.shape
    scale = (torch.randn(b, m) * torch.rand(b, 1)).clamp(-2, 2).exp()
    shared = torch.rand(b, 1) * 0.9
    angle = torch.randn(b, m) * torch.rand(b, 1) * 2
    low = torch.cat(
        [
            torch.diag_embed(scale * (1 - shared.square()).sqrt()),
            ((shared * scale) * angle.cos()).unsqueeze(-1),
            ((shared * scale) * angle.sin()).unsqueeze(-1),
        ],
        -1,
    )
    tot = G @ low
    # The upper levels may be much less noisy or more noisy. They may also
    # share almost all the errors of the sum of the base-level forecasts.
    rho = torch.rand(b, 1) * 1.25
    ratio = torch.rand(b, 1) * 3.2 - 2
    mode = torch.rand(b, 1)
    rho = torch.where(mode < 0.4, 1.0, torch.where(mode > 0.8, 0.0, rho))
    ratio = torch.where(mode < 0.4, torch.rand(b, 1) * 2.8 - 3.5, ratio)
    rs = (ratio + 0.45 * torch.randn(b, q)).clamp(-4, 1.8).exp()
    prop = rho + torch.randn(b, q) * rs * 0.22
    total = torch.cat([tot * prop.unsqueeze(-1), torch.diag_embed(tot.norm(dim=-1) * rs)], -1)
    L = torch.cat([nn.functional.pad(low, (0, q)), total], 1)
    white = torch.randn(b, n, L.shape[-1])
    lag = torch.where(torch.rand(b, 1, 1) < 0.45, 0.0, torch.rand(b, 1, 1) * 0.85)
    ind = torch.arange(n)
    white = torch.linalg.cholesky(lag ** ((ind[:, None] - ind[None, :]).abs())) @ white
    return white @ L.transpose(1, 2), L


def inputs(G, E):
    b, n, p = E.shape
    q, m = G.shape
    sd = E.square().mean(1).sqrt()
    scale = sd.mean(1, keepdim=True).clamp(min=1e-10)
    Z = E / scale.unsqueeze(1)
    L = (sd / scale).clamp(min=1e-6)
    H = Z / L.unsqueeze(1)
    D = Z[:, :, m:] - Z[:, :, :m] @ G.T
    gap = D.square().mean(1).sqrt().clamp(min=1e-6)
    C = (H.transpose(1, 2) @ (D / gap[:, None])) / n
    A = torch.cat([-G, torch.eye(q, dtype=G.dtype)], 1)
    absA = A.abs()
    wt = absA / absA.sum(0).clamp(min=1)
    dmax = (C.abs() * absA.T).amax(-1)
    dc = (C * A.T).sum(-1) / absA.sum(0).clamp(min=1)
    span = (L**2 @ absA.T).clamp(min=1e-8).sqrt()
    vol = (gap / span).clamp(min=1e-6)
    role = torch.zeros_like(L)
    role[:, m:] = 1

    def expand(v):
        return v.expand_as(L)

    x = torch.stack(
        [
            role,
            L.log().clamp(-6, 4) * 0.33,
            (H[:, 1:] * H[:, :-1]).mean(1),
            H.mean(1).abs(),
            dmax,
            dc,
            (C * C).mean(2).sqrt(),
            (vol.log() @ wt).clamp(-6, 4) * 0.33,
            (span.log() @ wt).clamp(-6, 4) * 0.33,
            expand(absA.sum(0).log1p() * 0.3),
            expand((absA.sum(1).log() @ wt) * 0.3),
            expand(vol.log().mean(1, keepdim=True).clamp(-6, 3) * 0.33),
            expand(C.abs().mean((1, 2))[:, None]),
            role * 0 + math.log(n) * 0.33,
            role * 0 + math.log(q) * 0.33,
            role * 0 + math.log(m) * 0.33,
        ],
        2,
    )
    return A, x, Z, L


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, 24))
        self.attn = nn.MultiheadAttention(24, 2, batch_first=True, dropout=0.0)
        self.output = nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 2))

    def forward(self, G, E):
        b, n, p = E.shape
        q, m = G.shape
        A, x, Z, L = inputs(G, E)
        h = self.inp(x)
        ctx = self.attn(h, h, h, need_weights=False)[0]
        penalty, gate = self.output(torch.cat([ctx, h], -1)).unbind(-1)
        # Add a scale-dependent diagonal. Learned penalties are relative to the second moments.
        d = penalty.clamp(-6, 6).exp() * L.square().clamp(min=2.0e-5)
        W = Z.transpose(1, 2) @ Z / n + torch.diag_embed(d)
        V = A @ W
        slope = torch.linalg.solve(V @ A.T, V)[:, :, :m]
        # An optional per-leaf shrinkage of corrections toward bottom up.
        slope = slope * gate[:, :m].sigmoid()[:, None, :]
        S = torch.cat([torch.eye(m, dtype=E.dtype), G])
        return S @ (torch.eye(p, dtype=E.dtype)[:m] - slope.transpose(1, 2) @ A)


def loss(P, E, L):
    future = (P @ L).square().sum(-1)
    estimated = (P @ E.transpose(1, 2)).square().mean(-1)
    # E[CRPS(N(mu,estimated),Y)] where (Y-mu) ~ N(0,future), up to a constant
    return (
        ((2 * (future + estimated)).sqrt() - estimated.clamp(min=1e-12).sqrt()).sum(1)
        / L.norm(dim=2).sum(1)
    ).mean()


def train(seed, steps=1600, batch=64):
    start = time.monotonic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net()
    optim = torch.optim.AdamW(net.parameters(), lr=0.002)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=steps, eta_min=0.00008)
    for i in range(steps):
        m = int(rng.choice([4, 6, 9, 12, 16, 24]))
        q = int(rng.integers(2, min(m, 7)))
        G = scheme(m, q, int(rng.integers(0, 5)))
        n = int(rng.choice([4, 8, 16, 32]))
        E, L = synthetic(G, n, batch)
        P = net(G, E)
        err = loss(P, E, L)
        assert err.isfinite()
        optim.zero_grad(set_to_none=True)
        err.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        optim.step()
        sch.step()
        if (i + 1) % 400 == 0:
            print(seed, i + 1, round(time.monotonic() - start, 1), round(err.item(), 4), flush=True)
    torch.save(net.state_dict(), HERE / f"model_{seed}.pt")


if __name__ == "__main__":
    torch.set_num_threads(3)
    for seed in SEEDS:
        train(seed)

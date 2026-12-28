"""Synthetic training of a set model for overlapping sums and maxima.
The network maps a short set of paired error scenarios to coherent draws.
Only the aggregate score tables and small trained models are retained.
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent


def masks(m):
    # Evaluation only. Bank of overlapping half- and quarter-length windows.
    spans = [(0, m)]
    for l in (m // 2, max(2, m // 4)):
        spans.extend(
            (i, i + l)
            for i in np.unique(np.linspace(0, m - l, 3 if l == m // 2 else 5).round().astype(int))
        )
    return np.stack(
        [(np.arange(m) >= a) & (np.arange(m) < b) for a, b in dict.fromkeys(spans)]
    ).astype(float)


def stats(x, M):
    sums = x @ M.T
    mx = x[:, :, None, :].masked_fill(~M.bool()[None, None], -torch.inf).amax(-1)
    return torch.cat((x, sums, mx), -1)


def rms(x, dim=1):
    return x.square().mean(dim, keepdim=True).clamp(min=1.0e-12).sqrt()


def transforms(z, M, present=None):
    """Eager, permutation-equivariant features and reference algorithms.
    The input is already scaled in common units. A missing summary has no impact.
    """
    r, m = M.shape
    b, n, _ = z.shape
    x = z[:, :, :m]
    dev = x - x.mean(1, keepdim=True)
    s = rms(dev)
    typical = rms(s, 2)
    s = s + 0.025 * typical
    if present is None:
        present = torch.ones(m + 2 * r, dtype=torch.bool, device=x.device)
    sm = present[m : m + r].to(x.dtype)
    pm = present[m + r :].to(x.dtype)
    count = M.sum(1)
    total = x @ M.T
    sq = (s * s) @ M.T
    high = x[:, :, None, :].masked_fill(~M.bool()[None, None], -torch.inf).amax(-1)
    # Discrepancies in each draw. Zero out a missing aggregate BEFORE any use.
    sums = torch.where(sm.bool(), z[:, :, m : m + r], total)
    maxima = torch.where(pm.bool(), z[:, :, m + r :], high)
    ds = sums - total
    dm = maxima - high
    # Weighted reconciliation of sums. A zero in sm removes a constraint entirely.
    A = sm[:, None] * M
    As = A * s
    var = (sums - sums.mean(1, keepdim=True)).square().mean(1)
    var = (var + 0.01 * sq[:, 0]) * sm + sq[:, 0] * (1 - sm)
    V = As @ As.transpose(1, 2) + torch.diag_embed(var)
    dx = (torch.linalg.solve(V, ds.transpose(1, 2)).transpose(1, 2) @ A) * s.square()
    # Correlation of the historical errors with the current discrepancies.
    gap = torch.cat((ds, dm), -1)
    relative = torch.cat((sq.sqrt(), (sq / count).sqrt()), -1)
    centre = gap.mean(1, keepdim=True)
    cross = gap - centre
    D = rms(cross) + 0.10 * relative
    link = cross / D
    # Multivariate regression with a ridge penalty in standardised units.
    eye = torch.eye(2 * r, device=x.device, dtype=x.dtype)
    gram = link.transpose(1, 2) @ link / n
    cov = link.transpose(1, 2) @ dev / n

    def conditional(alpha):
        K = torch.linalg.solve(gram + alpha * eye, cov)
        return -(gap / D) @ K

    reg = conditional(1.0)
    strong = conditional(0.1)
    # Local constraints on peaks. First lower values above a proposed maximum.
    # A positive shortfall is distributed across tied maxima.
    votes = M[None, None] * pm[None, None, :, None]
    which = (x[:, :, None, :] == high[:, :, :, None]) * votes
    tie = which.sum(-1, keepdim=True).clamp(min=1.0)
    inc = (which / tie * dm.clamp(min=0.0)[:, :, :, None]).sum(2) / which.sum(2).clamp(min=1.0)
    dec = ((x[:, :, None, :] - maxima[:, :, :, None]).relu() * votes).amax(2)
    peak = inc - dec
    # A fully shared change for each aggregate, averaged across memberships.
    local = ((ds / count) @ M) / (sm @ M).clamp(min=1.0)
    uniform = (dm @ M) / (pm @ M).clamp(min=1.0)
    spread = (dm.abs() @ M) / (pm @ M).clamp(min=1.0)
    # Candidate corrections are in the units of the original series.
    deltas = torch.stack([dx, reg, strong, peak, local, uniform], -1)
    return x, dev, s, typical, deltas, spread, which.sum(2) / (pm @ M).clamp(min=1.0), sm, pm


def features(z, M, present=None):
    x, dev, s, typical, delta, spread, which, sm, pm = transforms(z, M, present)
    n = x.shape[1]
    loc = x.mean(1, keepdim=True)
    prop = (dev / s).clamp(-8, 8)
    d = (delta / s.unsqueeze(-1)).clamp(-9, 9)
    # Invariant context across paired errors. Attention can borrow evidence from
    # other nodes but cannot access absolute dates, names or target outcomes.
    summary = torch.cat(
        [
            d.mean(1),
            d.square().mean(1).sqrt(),
            (d * prop.unsqueeze(-1)).mean(1),
            (s / typical).log().transpose(1, 2),
            ((loc - loc.mean(2, keepdim=True)) / typical).clamp(-8, 8).transpose(1, 2),
            which.mean(1).unsqueeze(-1),
            (spread.mean(1) / s[:, 0]).clamp(0, 8).unsqueeze(-1),
            (prop[:, 1:] * prop[:, :-1]).mean(1).unsqueeze(-1),
            (prop**3).mean(1).clamp(-3, 3).unsqueeze(-1),
            torch.ones_like(s.transpose(1, 2)) * math.log(n) / 3,
            torch.ones_like(s.transpose(1, 2)) * (sm @ M).log1p()[:, None],
            torch.ones_like(s.transpose(1, 2)) * (pm @ M).log1p()[:, None],
        ],
        -1,
    )
    return x, dev, s, delta, d, prop, which, summary


class Reconciler(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(27, 32), nn.SiLU(), nn.Linear(32, 32))
        self.att = nn.MultiheadAttention(32, 2, batch_first=True, dropout=0.0)
        self.read = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 10))
        self.local = nn.Sequential(nn.Linear(8, 12), nn.SiLU(), nn.Linear(12, 7))
        self.read[-1].bias.data.zero_()
        self.read[-1].bias.data[0] = 1.65

    def forward(self, state):
        x, dev, s, delta, d, prop, which, summary = state
        z = self.embed(summary)
        msg = self.att(z, z, z, need_weights=False)[0]
        coeff = self.read(torch.cat([z, msg], -1))[:, None, :, :]
        local = self.local(torch.cat([d, prop.unsqueeze(-1), which.unsqueeze(-1)], -1))
        a = torch.softmax(coeff[:, :, :, :7] + local, -1)
        # Restrict extreme changes on regime shifts. A second channel learns
        # dispersion and asymmetry using the same inputs as the other rules.
        cap = (dev.abs() + s * 3).unsqueeze(-1)
        shift = (delta.clamp(min=-cap, max=cap) * a[:, :, :, 1:]).sum(-1)
        shape = coeff[:, :, :, 7:].tanh()
        adjust = (
            0.65 * shape[:, :, :, 0] * dev
            + 0.18 * shape[:, :, :, 1] * (prop.square() - 1) * s
            + 0.45 * shape[:, :, :, 2] * s
        )
        return x + shift + adjust


def sample_prior(rng, b, n, m, mode="train"):
    """Draw independent problems, each with a common forecast-error mechanism.
    The truth, aggregate forecasts and bottom forecasts share latent shocks.
    """
    t = n + 1
    rand = lambda *d: torch.rand(b, *d)
    normal = lambda *d: torch.randn(b, *d)
    if mode == "train":
        mat = [np.ones(m)]
        for _ in range(int(rng.integers(1, 9))):
            mask = np.zeros(m)
            length = int(rng.integers(2, m))
            if rng.random() < 0.5:
                ix = int(rng.integers(m - length + 1))
                mask[ix : ix + length] = 1
            else:
                mask[rng.choice(m, length, replace=False)] = 1
            mat.append(mask)
        M = torch.tensor(np.unique(mat, axis=0), dtype=torch.float32)
    else:
        M = torch.tensor(masks(m), dtype=torch.float32)
    r = len(M)
    ar = rand(1, 1) * 0.98
    grid = torch.arange(m)
    kernel = ar ** ((grid[:, None] - grid[None]).abs())
    chol = torch.linalg.cholesky(kernel)
    scale = (normal(1, m) * rand(1, 1) * 0.85).clamp(-2, 2).exp()

    def noise():
        return (normal(t, m) @ chol.transpose(1, 2)) * scale

    season = normal(1, m) * rand(1, 1) * 3.0
    latent = season + 0.6 * noise() + rand(1, 1) * normal(t, 1) * 1.5
    # Some uncertainty cannot be predicted at either level. The ratio of the two
    # provider errors varies across series and tasks.
    residual = noise()
    if mode == "tails":
        residual = residual / torch.sqrt((normal(t, 4) ** 2).mean(2, keepdim=True) + 0.01)
    truth = latent + residual
    u0 = (rand(1, 1) * 3.9 - 2.6).exp()
    u1 = (rand(1, 1) * 3.9 - 2.6).exp()
    if mode == "shift":
        # The aggregate supplier degrades abruptly at the final origin.
        u1 = u1.expand(-1, t, -1).clone()
        u1[:, -1] *= 8
    noisy = latent + noise() * u0 + normal(1, m) * u0 * rand(1, 1) * 0.4
    common = rand(1, 1)
    view = latent + common * (noisy - latent) + (1 - common) * noise() * u1
    low = stats(noisy, M)
    high = stats(view, M)
    size = M.sum(1)
    vol = (scale.square() @ M.T).sqrt()
    gain = rand(1, 1) * 1.1 - 0.1
    first = high[:, :, m : m + r] + vol * normal(t, r) * u1 * 0.55
    second = high[:, :, m + r :] + vol / size.sqrt() * (
        normal(t, r) * u1 * 0.5 + gain * size.log().sqrt()
    )
    base = torch.cat([low[:, :, :m], first, second], -1)
    actual = stats(truth, M)
    draws = base[:, -1:] + actual[:, :-1] - base[:, :-1]
    present = torch.ones(m + 2 * r, dtype=torch.bool)
    if mode == "train":
        if rng.random() < 0.35:
            present[m:] = torch.rand(2 * r) > 0.50
    return draws, M, present, truth[:, -1]


def crps(x, y):
    n = x.shape[1]
    w = (2 * torch.arange(n, device=x.device) + 1 - n) / n**2
    return (x - y[:, None]).abs().mean(1) - (x.sort(1).values * w[:, None]).sum(1)


def objective(a, target, M):
    # Average proper scores at each resolution. Extra summaries are recomputed
    # from the bottom-level draws, even when some inputs are missing.
    n = a.shape[-1]
    r = len(M)
    f = stats(a, M)
    y = stats(target[:, None], M)[:, 0]
    parts = crps(f, y)
    base = parts[:, :n].mean(1)
    totals = (parts[:, n : n + r] / M.sum(1)).mean(1)
    peaks = parts[:, n + r :].mean(1)
    return (base + totals + peaks) / 3


def train(seed, updates=2100):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Reconciler()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates, eta_min=0.00008)
    start = time.monotonic()
    for i in range(updates):
        m = int(rng.choice([5, 7, 9, 10, 14, 18, 22, 30]))
        n = int(rng.choice([4, 8, 12, 16]))
        draws, M, present, target = sample_prior(rng, 80, n, m)
        state = features(draws, M, present)
        out = net(state)
        scale = state[2].mean((1, 2))
        loss = (objective(out, target, M) / scale).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.4)
        opt.step()
        sched.step()
        if (i + 1) % 350 == 0:
            print(
                seed,
                i + 1,
                "loss",
                round(loss.item(), 4),
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    torch.save(net.state_dict(), HERE / f"model_{seed}.pt")


def load():
    out = []
    for seed in [107, 219, 541]:
        net = Reconciler()
        net.load_state_dict(
            torch.load(HERE / f"model_{seed}.pt", map_location="cpu", weights_only=True)
        )
        out.append(net.eval())
    return out


if __name__ == "__main__":
    torch.set_num_threads(3)
    for k in map(int, sys.argv[1:]) if len(sys.argv) > 1 else [107, 219, 541]:
        train(k)

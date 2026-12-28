"""An exploratory, bounded, CRPS-trained alternative. Training sees synthetic data only.
The current discrepancy is known before outcomes arrive. A draw from the predicted
error distribution is a projected member of the history or its negative.
"""

import time

import torch
from prior import HERE, features, synthetic
from torch import nn


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        h = 32
        self.inc = nn.Sequential(nn.Linear(18, h), nn.SiLU(), nn.Linear(h, h))
        self.attn = nn.MultiheadAttention(h, 2, batch_first=True, dropout=0.0)
        self.out = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, 1))

    def forward(self, u, d):
        v, L, _, _ = features(u)
        ds = u.sum(-1).square().mean(1, keepdim=True).sqrt()
        signed = u.sum(-1).mean(1, keepdim=True)
        a = (d.abs() / (ds + 1.0e-12)).log1p().clamp(max=5.0)
        b = (d * signed / (ds.square() + 1.0e-15)).clamp(-5.0, 5.0)
        z = self.inc(
            torch.cat(
                [v, a[:, :, None].expand_as(v[:, :, :1]), b[:, :, None].expand_as(v[:, :, :1])], -1
            )
        )
        attn, _ = self.attn(z, z, z, need_weights=False)
        logits = self.out(torch.cat([z, attn], -1)).squeeze(-1)
        return torch.softmax(logits + L.log(), dim=-1)


def loss_fn(x, net):
    u, e = x[:, :-1], x[:, -1]
    d = e.sum(-1, keepdim=True)
    w = net(u, d)
    pred = e - d * w
    errors = u - u.sum(-1, keepdim=True) * w[:, None]
    draws = torch.cat([errors, -errors], dim=1)
    n = draws.shape[1]
    coeff = (torch.arange(n) * 2 + 1 - n) / n**2
    crps = (pred[:, None] - draws).abs().mean(1) - (
        draws.sort(1).values * coeff[None, :, None]
    ).sum(1)
    denom = u.square().mean(1).sqrt().sum(1).clamp(min=1.0e-7)
    return (crps.sum(1) / denom).mean()


def train(seed):
    torch.manual_seed(seed)
    net = Forecast()
    steps = 1600
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00012)
    start = time.monotonic()
    for i in range(steps):
        p = [3, 4, 5, 7, 9, 12, 17, 24, 33, 49][int(torch.randint(10, ()).item())]
        n = [4, 8, 16, 32][int(torch.randint(4, ()).item())]
        u, _, _ = synthetic(128, n + 1, p)
        loss = loss_fn(u, net)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()
        sch.step()
        if (i + 1) % 400 == 0:
            print(
                seed, i + 1, round(time.monotonic() - start, 1), round(loss.item(), 5), flush=True
            )
    net.eval()
    with torch.no_grad():
        u, _, _ = synthetic(128, 9, 9)
        d = u[:, -1].sum(-1, keepdim=True)
        u = u[:, :-1]
        idx = torch.cat([torch.tensor([0]), torch.randperm(8) + 1])
        w = net(u, d)
        torch.testing.assert_close(
            net(u[:, :, idx] * 2, d * 2), w[:, idx], atol=5.0e-5, rtol=1.0e-4
        )
        torch.testing.assert_close(w.sum(-1), torch.ones(len(u)), atol=2.0e-5, rtol=1.0e-5)
    torch.save(net.state_dict(), HERE / f"crps_{seed}.pt")


if __name__ == "__main__":
    torch.set_num_threads(3)
    for seed in [17, 23, 41]:
        train(seed)

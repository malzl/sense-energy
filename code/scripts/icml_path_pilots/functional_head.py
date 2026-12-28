"""One shared quantile-output network for sum, maximum, minimum and largest absolute change.
Training receives only prior simulations and M4. Model features exclude future labels.
"""

import os
import time

import numpy as np
import torch
from learn_data import BANK, HORIZONS, LEVELS
from panel import RESULT
from torch import nn

KNOTS = np.array([0.01] + [i / 20 for i in range(1, 20)] + [0.99])
MODELS = ["chronos2", "base", "timestral"]


def positions(masks, device):
    m = np.asarray(masks, dtype=bool)
    n = m.sum(1)
    assert (n >= 2).all()
    order = np.argsort(np.where(m, np.arange(m.shape[1]), m.shape[1]), axis=1)[:, : max(n)]
    on = np.arange(max(n)) < n[:, None]
    return (
        torch.as_tensor(order, device=device),
        torch.as_tensor(on, device=device),
        torch.as_tensor(n, device=device, dtype=torch.float32),
    )


def summarise(x, pos):
    ids, on, count = pos
    x = x[:, ids]
    avg = (x * on).sum(-1) / count
    mx = x.masked_fill(~on, -torch.inf).amax(-1)
    mn = x.masked_fill(~on, torch.inf).amin(-1)
    ramp = torch.diff(x, dim=-1).abs().masked_fill(~on[:, 1:], 0).amax(-1)
    return torch.stack([avg, mx, mn, ramp], -1)


def features(q, qd, ctx, masks, gap):
    """Location-equivariant features and reference profiles on each mask."""
    device = q.device
    q, qd = q.sort(-1).values, qd.sort(-1).values
    pos = positions(masks, device)
    ids, on, count = pos
    med = q[..., 3]
    b, h = med.shape
    m = torch.as_tensor(masks, dtype=torch.float32, device=device) / count[:, None]
    c = ctx[:, -384:]
    center = torch.nanmean(c, 1, keepdim=True)
    valid = torch.isfinite(c)
    c = torch.where(valid, c - center, 0)
    std = (c.square().sum(-1) / valid.sum(-1).clamp(min=1)).sqrt().clamp(min=1e-8)
    absdiff = torch.diff(c, dim=-1).abs() * (valid[:, 1:] & valid[:, :-1])
    s = ((q[..., -1] - q[..., 0]) / 3.29) @ m.T
    scale = (s + 0.025 * std[:, None]).clamp(min=1e-8)
    ref = summarise(med, pos)
    feat = []

    def add(x):
        feat.append(torch.broadcast_to(x, scale.shape))

    for j in (0, 1, 2, 4, 5, 6):
        v = summarise(q[..., j], pos)
        for k in range(4):
            add((v[..., k] - ref[..., k]) / scale)
    for x in [
        qd[..., 3].abs(),
        qd[..., -1] - qd[..., 0],
        qd[..., 5] - qd[..., 1],
        (qd[..., -1] + qd[..., 0] - 2 * qd[..., 3]).abs(),
        q[..., -1] - q[..., 0],
    ]:
        v = summarise(x, pos)
        for k in (0, 1, 2):
            add(v[..., k] / scale)
    for k in (1, 2):
        add((ref[..., k] - ref[..., 0]) / scale)
    add(ref[..., 3] / scale)
    add((ref[..., 0] - center) / scale)
    add(std[:, None] / scale)
    add(absdiff.amax(-1, keepdim=True) / scale)
    add(absdiff.sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp(min=1) / scale)
    for lag in (1, 2, 4, 7, 12, 24, 48):
        if c.shape[1] <= lag:
            add(torch.zeros_like(scale))
        else:
            add(
                (c[:, lag:] * c[:, :-lag]).sum(-1, keepdim=True)
                / c.square().sum(-1, keepdim=True).clamp(min=1e-10)
            )
    start = ids[:, 0]
    end = (ids * on).amax(1)
    for v in (
        count,
        count / h,
        end - start + 1,
        (end - start + 1) / count,
        start / h,
        end / h,
        start + int(gap) + 1,
    ):
        add(v.float())
    return torch.asinh(torch.stack(feat, -1)).clamp(-8, 8), ref, scale, pos


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.net(x) * 0.4


def network(n):
    w = 448
    return nn.Sequential(
        nn.Linear(n, w),
        *[Residual(w) for _ in range(5)],
        nn.LayerNorm(w),
        nn.Linear(w, 4 * len(KNOTS)),
        nn.Unflatten(-1, (4, len(KNOTS))),
    )


def windows(h, rng):
    group = [np.ones(h, bool)]
    for k in range(23):
        if k % 4 == 0:
            s = rng.choice(h, 2, replace=False)
            m = np.zeros(h, bool)
            m[s] = True
        else:
            length = min(h, int(2 ** rng.uniform(1, np.log2(h) + 0.05)))
            start = rng.integers(0, h - length + 1)
            m = (np.arange(h) >= start) & (np.arange(h) < start + length)
        group.append(m)
    return np.stack(group)


def prepare():
    X, Y, valid = [], [], []
    for name in MODELS:
        rng = np.random.default_rng(9001)
        for h, gap in HORIZONS:
            with np.load(BANK / f"{name}_{h}_{gap}.npz") as f:
                q, qd, x, y = [
                    torch.as_tensor(f[k], device="cuda") for k in ("q", "qd", "ctx", "y")
                ]
                for lo in range(0, len(x), 128):
                    sl = slice(lo, lo + 128)
                    m = windows(h, rng)
                    feat, r, s, pos = features(q[sl], qd[sl], x[sl], m, gap)
                    labels = (summarise(y[sl], pos) - r) / s[:, :, None]
                    X.append(feat.flatten(0, 1))
                    Y.append(labels.flatten(0, 1))
                    valid.append(np.repeat(f["valid"][sl], len(m)))
    a, b = torch.cat(X), torch.cat(Y)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return a, b, torch.as_tensor(np.concatenate(valid), device="cuda")


def train():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    torch.manual_seed(187)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    t = time.monotonic()
    x, y, v = prepare()
    model = network(x.shape[1]).cuda()
    fit, hold = torch.where(~v)[0], torch.where(v)[0]
    print(
        "train",
        len(fit),
        "validation",
        len(hold),
        "params",
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.01, fused=True)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12, eta_min=3e-5)
    tau = torch.as_tensor(KNOTS, dtype=torch.float32, device="cuda")

    def risk(i):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = model(x[i])
        err = y[i, :, None] - raw.float()
        return ((tau - (err < 0).float()) * err).mean()

    best = np.inf
    for epoch in range(12):
        model.train()
        for i in fit[torch.randperm(len(fit), device="cuda")].split(2048):
            opt.zero_grad(set_to_none=True)
            loss = risk(i)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()
        model.eval()
        with torch.no_grad():
            val = sum((risk(i) * len(i)) for i in hold.split(2048)).item() / len(hold)
        if val < best:
            torch.save(
                dict(state=model.state_dict(), n=x.shape[1], epoch=epoch + 1, valid=val),
                RESULT / "functional.pt",
            )
            best = val
        print(epoch + 1, round(val, 6), round(time.monotonic() - t, 1), flush=True)


def read_head():
    ck = torch.load(RESULT / "functional.pt", map_location="cpu", weights_only=True)
    model = network(ck["n"])
    model.load_state_dict(ck["state"])
    return model.cuda().eval()


@torch.no_grad()
def infer(model, q, qd, levels, ctx, masks, gap, positive):
    ix = [np.argmin(abs(np.asarray(levels) - z)) for z in LEVELS]
    x, r, s, pos = features(q[..., ix], qd[..., ix], ctx, masks, gap)
    out = r[..., None] + s[:, :, None, None] * model(x).sort(-1).values
    out[:, :, 0] *= pos[2][None, :, None]
    out[:, :, 3].clamp_(min=0)
    if positive:
        out.clamp_(min=0)
    return out


if __name__ == "__main__":
    train()

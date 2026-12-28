"""Pure NumPy and PyTorch operations. These functions require no clinical data."""

import os

import numpy as np
import torch
from torch import nn

T = int(os.environ.get("SPANS_SLOTS", 48))
assert T in (24, 48, 96)
H, B = T // 4, 4
STEP = 0.05


def gap(Y, k):
    # (..., slots)
    M = Y.max(-1, keepdims=True)
    lo = np.maximum.accumulate(Y, axis=-1)[..., :-k]
    hi = np.maximum.accumulate(Y[..., ::-1], axis=-1)[..., ::-1][..., k:]
    outside = np.maximum(
        np.concatenate([lo[..., :1] * 0, lo], -1), np.concatenate([hi, hi[..., :1] * 0], -1)
    )
    return M - outside


def soft_targets(obs):
    """Last two axes are length minus one, first position. Overflow is the remaining mass."""
    n = len(obs)
    f = np.zeros((n, B, H + 2, T + 1), np.float64)
    prob = np.zeros((n, B, H, T), np.float32)
    for k in range(1, H + 1):
        m = T - k + 1
        g = gap(obs, k)
        f[:, :, k, :m] = np.clip(g[:, None, :] / STEP - np.arange(B)[None, :, None], 0, 1)
        prob[:, :, k - 1, :m] = (
            f[:, :, k, :m]
            - f[:, :, k - 1, :m]
            - f[:, :, k - 1, 1 : m + 1]
            + f[:, :, k - 2, 1 : m + 1]
        )
    assert np.min(prob) > -1e-6
    prob = np.maximum(prob, 0).reshape(n, B, -1)
    null = 1 - prob.sum(-1, keepdims=True)
    assert np.min(null) > -1e-5
    return np.concatenate([prob, np.maximum(null, 0)], axis=-1)


def recover(p, k):
    # For a window of width k, sum over all start/length pairs fitting inside.
    mass = p[:, :, :-1].reshape(-1, B, H, T)
    tmp = np.cumsum(mass[:, :, :k], 2)
    result = sum(tmp[:, :, k - i - 1, i : i + T - k + 1] for i in range(k))
    return np.cumsum(result, axis=1) / np.arange(1, B + 1)[None, :, None]


class Net(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(nf, 48, 1),
            nn.SiLU(),
            nn.Conv1d(48, 48, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(48, 48, 5, padding=4, dilation=2),
            nn.SiLU(),
            nn.Conv1d(48, 48, 5, padding=8, dilation=4),
            nn.SiLU(),
        )
        self.mix = nn.Sequential(nn.Conv1d(96, 48, 1), nn.SiLU())
        self.head = nn.Conv1d(48, B * H, 1)
        self.other = nn.Linear(48, B)
        self.register_buffer(
            "invalid",
            torch.tensor((np.arange(H)[:, None] + np.arange(T)[None, :] >= T).reshape(1, 1, -1)),
        )

    def forward(self, x, direct=False):
        z = self.encoder(x)
        s = z.amax(2)
        h = self.mix(torch.cat([z, s[:, :, None].expand_as(z)], dim=1))
        p = self.head(h).reshape(len(x), B, -1).masked_fill(self.invalid, -1000.0)
        if direct == "logits":
            return p
        if direct:
            return p.sigmoid()
        # Baseline log odds close to uniform among feasible spans and 50% overflow.
        return torch.cat([p, self.other(s)[:, :, None] + 5], dim=2).log_softmax(2)


class Nested(Net):
    def __init__(self, nf):
        super().__init__(nf)
        # A[u,v] = 1 when earlier u is contained in later v. Overflow is absorbing.
        left = np.tile(np.arange(T), H)
        right = left + np.repeat(np.arange(H), T)
        ok = right < T
        order = (left[:, None] >= left[None, :]) & (right[:, None] <= right[None, :])
        A = np.zeros((H * T + 1, H * T + 1), np.float32)
        A[:-1, :-1] = order & ok[:, None] & ok[None, :]
        A[:, -1] = 1.0
        self.register_buffer("order", torch.from_numpy(A))

    def distribution(self, x, marginal):
        z = self.encoder(x)
        s = z.amax(2)
        h = self.mix(torch.cat([z, s[:, :, None].expand_as(z)], dim=1))
        logits = self.head(h).reshape(len(x), B, -1).masked_fill(self.invalid, -1000.0)
        logits = torch.cat([logits, self.other(s)[:, :, None]], dim=2)
        h = logits - logits.amax(2, keepdims=True)
        a = h.exp()
        f = a[:, 0]
        logz = f.sum(1).log()
        fs = [f / f.sum(1, keepdims=True)]
        for band in range(1, B):
            f = a[:, band] * (fs[-1] @ self.order)
            norm = f.sum(1)
            fs.append(f / norm[:, None])
            logz = logz + norm.log()
        if not marginal:
            return logz, h
        post = [fs[-1]]
        b = torch.ones_like(fs[-1])
        for band in range(B - 2, -1, -1):
            b = (b * a[:, band + 1]) @ self.order.T
            b = b / b.sum(1, keepdims=True)
            v = b * fs[band]
            post.append(v / v.sum(1, keepdims=True))
        return torch.stack(list(reversed(post)), 1)

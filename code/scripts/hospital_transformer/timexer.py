"""TimeXer (Wang et al., NeurIPS 2024) with a quantile head and known future inputs.

Follows the authors' code: non-overlapping patches of demand, one learnable
global token, self-attention over both, cross-attention from the global token
to one token per external series, a feed-forward step and post-normalisation.

Two changes. External series cover the look-back and the forecast week, because
the calendar and the weather forecast are known at issue. The head returns 103
quantiles instead of one value, through a shared low-rank map.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        self.heads, self.dropout = heads, dropout

    def forward(self, x, context):
        b, n, d = x.shape
        q = self.q(x).view(b, n, self.heads, -1).transpose(1, 2)
        k, v = self.kv(context).view(b, context.shape[1], 2, self.heads, -1).permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout * self.training)
        return self.out(z.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, width, heads, dropout, external):
        super().__init__()
        self.attend = Attention(width, heads, dropout)
        self.cross = Attention(width, heads, dropout) if external else None
        self.norm1, self.norm3 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width) if external else None
        self.feed = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * width, width),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, external):
        x = self.norm1(x + self.drop(self.attend(x, x)))
        if self.cross is not None:
            g = x[:, -1:]
            g = self.norm2(g + self.drop(self.cross(g, external)))
            x = torch.cat([x[:, :-1], g], dim=1)
        return self.norm3(x + self.feed(x))


class TimeXer(nn.Module):
    def __init__(
        self,
        lookback,
        horizon,
        levels,
        external=0,
        patch=24,
        width=128,
        blocks=2,
        heads=8,
        dropout=0.1,
        rank=16,
        token=32,
    ):
        super().__init__()
        n = lookback // patch
        assert n * patch == lookback
        self.patch, self.horizon, self.rank = patch, horizon, rank
        self.embed = nn.Linear(patch, width, bias=False)
        self.whole = nn.Parameter(torch.randn(1, 1, width))
        pos = torch.arange(n)[:, None] * torch.exp(
            torch.arange(0, width, 2) * (-math.log(10000.0) / width)
        )
        self.register_buffer("position", torch.stack([pos.sin(), pos.cos()], -1).flatten(1)[None])
        self.external = nn.Linear(lookback + horizon, width) if external else None
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(width, heads, dropout, bool(external)) for _ in range(blocks)]
        )
        self.norm = nn.LayerNorm(width)
        self.reduce = nn.Linear(width, token)
        self.head = nn.Linear((n + 1) * token, horizon * rank)
        self.quantiles = nn.Linear(rank, levels)

    def forward(self, x, external=None):
        """x[batch, lookback], external[batch, series, lookback + horizon]."""
        mean = x.mean(1, keepdim=True)
        sd = (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()
        z = self.embed(((x - mean) / sd).unfold(1, self.patch, self.patch)) + self.position
        z = self.drop(torch.cat([z, self.whole.expand(len(x), -1, -1)], dim=1))
        e = self.drop(self.external(external)) if self.external is not None else None
        for block in self.blocks:
            z = block(z, e)
        z = self.head(self.reduce(self.norm(z)).flatten(1)).view(len(x), self.horizon, self.rank)
        return self.quantiles(z).float() * sd[..., None] + mean[..., None]

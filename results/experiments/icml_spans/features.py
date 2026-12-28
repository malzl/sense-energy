import numpy as np
import torch
from peak_spans import B, H, Net, T
from torch import nn


def timing(x):
    share = x == x.max(axis=1, keepdims=True)
    return share / share.sum(axis=1, keepdims=True)


class Length(Net):
    def __init__(self, nf):
        super().__init__(nf)
        # Match the temporal encoder. Pool evidence across time for 13 duration outcomes.
        self.classifier = nn.Sequential(nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, B * (H + 1)))

    def forward(self, x):
        z = self.encoder(x)
        s = z.amax(2)
        h = self.mix(torch.cat([z, s[:, :, None].expand_as(z)], dim=1))
        hidden = torch.cat([h.amax(2), h.mean(2)], dim=1)
        return self.classifier(hidden).reshape(len(x), B, H + 1).log_softmax(-1)


def features(q, old, paths, meta):
    """Only q, pre-issue records, derived paths and known calendar information are predictors."""
    n = len(q)

    def profile(x):
        return x - x.max(-1, keepdims=True)

    def const(x):
        return np.broadcast_to(np.array(x).reshape(-1, 1), (n, T))

    x = [
        const(np.ones(n)),
        const(meta.week.to_numpy() >= 5),
        const(meta.week.to_numpy() / 6),
        const(q[:, :, 6].mean(1)),
        const(q[:, :, 6].max(1)),
    ]
    for period in (1, 2, 3):
        h = np.arange(T)[None, :] * period * 2 * np.pi / T
        x.extend([np.broadcast_to(z, (n, T)) for z in [np.sin(h), np.cos(h)]])
    for idx in [0, 1, 3, 6, 9, 11, 12]:
        x.append(profile(q[:, :, idx]) * 5)
        if idx != 6:
            x.append((q[:, :, idx] - q[:, :, 6]) * 5)
    for data in [paths, old]:
        u = profile(data)
        x.extend([u.mean(1) * 5, u.std(1) * 5, timing(data.transpose(0, 2, 1)).mean(2) * 10])
        for s in [0.025, 0.05, 0.1, 0.2]:
            left = (u > -s).argmax(2)
            right = T - 1 - (u[:, :, ::-1] > -s).argmax(2)
            x.extend(
                [
                    (u > -s).mean(1),
                    (left[:, :, None] == np.arange(T)).mean(1) * 5,
                    (right[:, :, None] == np.arange(T)).mean(1) * 5,
                ]
            )
    return np.stack(x, axis=1).clip(-10, 10).astype("float32")

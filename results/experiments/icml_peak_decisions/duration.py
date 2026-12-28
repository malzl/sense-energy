"""Compare with direct probabilistic prediction of near-peak duration on exactly the same data."""

import numpy as np
import torch
from compare import report
from observed import duration
from spans import OUT, B, H, Net, T, load_data, log
from substitution import fit_once
from torch import nn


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


def length_fit(x, y, xt, seed=413):
    torch.manual_seed(seed)
    y = torch.cat([y[:, :, :-1].reshape(-1, B, H, T).sum(-1), y[:, :, -1:]], dim=-1)
    mu = x.mean((0, 2), keepdims=True)
    sd = x.std((0, 2), keepdims=True).clamp(min=0.1)
    x = ((x - mu) / sd).clamp(-6, 6)
    xt = ((xt - mu) / sd).clamp(-6, 6)
    net = Length(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 15, eta_min=0.0004)
    for epoch in range(15):
        for ii in torch.randperm(len(x)).split(256):
            output = net(x[ii])
            loss = -(output * y[ii]).sum(2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        if epoch in [0, 14]:
            log("duration epoch", epoch + 1, loss.detach().item())
    net.eval()
    with torch.inference_mode():
        return torch.cat([net(v).exp().cumsum(2)[:, :, :-1] for v in xt.split(256)]).numpy()


def rank_duration(paths):
    # CDF of minimum duration via maximal relief across starts. Band labels are exact.
    from compare import gap

    total = []
    for k in range(1, H + 1):
        a = gap(paths, k).max(2)
        total.append(np.clip(a[:, :, None] / 0.05 - np.arange(4)[None, None, :], 0, 1).mean(1))
    return np.stack(total, axis=2)


def compare_models():
    torch.set_num_threads(3)
    x, y, dev, _ = load_data(True)
    xt, yt, meta, bag = load_data(False)
    direct = length_fit(x, y, xt)
    predict = fit_once(x, y, 413)
    nested = np.concatenate([duration(predict(part)) for part in xt.split(256)])
    actual = duration(yt.numpy())
    pe = np.concatenate([rank_duration(err) for obs, err, lvl, med in bag])
    pl = np.concatenate([rank_duration(lvl) for obs, err, lvl, med in bag])
    tests = dict(
        whole_day=pe,
        levels=pl,
        levels_half=(pe + pl) / 2,
        nested=nested,
        nested_half=(nested + pe) / 2,
        duration=direct,
        duration_half=(direct + pe) / 2,
    )
    scores = {}
    for name, p in tests.items():
        b = 0.5 * (p**2 - 2 * p * actual + actual).sum(2)
        scores[name] = dict(duration_average=b.mean(1), duration_first=b[:, 0])
    out = report(meta, scores, ["whole_day", "duration", "duration_half", "levels_half"])
    log(
        out.query('ref=="whole_day" & group=="all"')
        .pivot(index="method", columns="metric", values="mean")
        .round(5)
        .to_string()
    )
    out.to_csv(OUT / "duration.csv", index=False)


if __name__ == "__main__":
    compare_models()

"""One model per loss, with a common encoder and training schedule."""

import sys
import time

import numpy as np
import torch
from data import LOCAL, load
from features import Length
from peak_spans import B, H, Nested, Net, T, recover


def build_targets(raw, kind):
    if kind == "length":
        y = torch.from_numpy(raw)
        return torch.cat([y[:, :, :-1].reshape(-1, B, H, T).sum(-1), y[:, :, -1:]], dim=-1)
    if kind not in ["value", "survival"]:
        return torch.from_numpy(raw)
    v = np.zeros((len(raw), B, H, T), np.float32)
    for k in range(1, H + 1):
        a = recover(raw, k)
        if kind == "survival":
            a = np.diff(a * np.arange(1, B + 1)[None, :, None], axis=1, prepend=0)
        v[:, :, k - 1, : T - k + 1] = a
    return torch.from_numpy(v.reshape(len(raw), B, -1)).clamp(0, 1)


def block(kind, features):
    cls = {"nested": Nested, "length": Length}.get(kind, Net)
    return cls(features)


def model_file(domain, kind, seed, frac):
    return LOCAL / domain / f"{kind}_{seed}_{frac}.pt"


def fit(domain, kind, seed, frac=100):
    start = time.monotonic()
    out = model_file(domain, kind, seed, frac)
    torch.manual_seed(seed)
    x = load(domain, "train", "x")
    y = load(domain, "train", "label")
    if frac != 100:
        # Fixed, nested subsets. This is a label budget with the same historical summaries available.
        sel = np.sort(np.random.default_rng(42).permutation(len(x))[: max(1, len(x) * frac // 100)])
        x, y = x[sel], y[sel]
    x = torch.from_numpy(x)
    y = build_targets(y, kind)
    if kind == "raw":
        x = x[:, np.r_[0:4, 5:11, 39:54]]
    mu = x.mean((0, 2), keepdims=True)
    sd = x.std((0, 2), keepdims=True).clamp(min=0.1)
    x = ((x - mu) / sd).clamp(-6, 6)
    arch = "nested" if kind == "raw" else kind
    net = block(arch, x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.002)
    epochs = 15
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0004)
    for epoch in range(epochs):
        loss_sum = 0.0
        for ii in torch.randperm(len(x)).split(256):
            if arch == "nested":
                z, h = net.distribution(x[ii], False)
                loss = (z - (h * y[ii]).sum((1, 2))).mean() / B
            elif arch in ["value", "survival"]:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    net(x[ii], "logits"), y[ii]
                )
            else:
                loss = -(net(x[ii]) * y[ii]).sum(2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            loss_sum += loss.detach().item() * len(ii)
        sched.step()
        if epoch in [0, 14]:
            print(
                domain,
                kind,
                seed,
                frac,
                len(x),
                epoch + 1,
                loss_sum / len(x),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    assert np.isfinite(loss_sum)
    torch.save(
        dict(net=net.state_dict(), mu=mu, sd=sd, kind=kind, seed=seed, frac=frac, n=len(x)), out
    )


def predict(domain, kind, seed, frac, xt):
    ck = torch.load(model_file(domain, kind, seed, frac), map_location="cpu", weights_only=True)
    mu = ck["mu"]
    arch = "nested" if kind == "raw" else kind
    net = block(arch, mu.shape[1])
    net.load_state_dict(ck["net"])
    net.eval()
    with torch.inference_mode():
        if kind == "raw":
            xt = xt[:, np.r_[0:4, 5:11, 39:54]]
        xx = ((torch.from_numpy(xt) - mu) / ck["sd"]).clamp(-6, 6)

        def pred(z):
            if arch == "nested":
                return net.distribution(z, True)
            if arch in ["value", "survival"]:
                return net(z, True)
            return net(z).exp()

        return torch.cat([pred(x) for x in xx.split(256)]).numpy()


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    domain, kinds, seeds, fraction = sys.argv[1:5]
    for frac in map(int, fraction.split(",")):
        for seed in map(int, seeds.split(",")):
            for kind in kinds.split(","):
                fit(domain, kind, seed, frac)

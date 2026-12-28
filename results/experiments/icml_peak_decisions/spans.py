"""Pilot. Learn probabilities of contiguous spans for fixed bands of normalised peak relief.
No identifiers, meter traces, trained models or per-day predictions are exported.
"""

from time import monotonic

import numpy as np
import pandas as pd
import torch
from compare import OUT, assemble, cases, gap, report, score, select, timing
from peak_spans import STEP as STEP
from peak_spans import B as B
from peak_spans import H as H
from peak_spans import Net as Net
from peak_spans import T as T
from peak_spans import recover as recover
from peak_spans import soft_targets as soft_targets

K = (4, 8, 12)
D = (1, 2, 4)
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.manual_seed(413)
rng = np.random.default_rng(413)
start = monotonic()


def log(*args):
    print(round(monotonic() - start, 1), *args, flush=True)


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


def load_data(early):
    x = []
    labels = []
    info = []
    bag = []
    for m, q, order, obs, old, _scale, _hist in cases(early):
        daily = assemble(q, order)
        levels = assemble(q, old.transpose(0, 2, 1).argsort(-1, kind="stable").argsort(-1))
        x.append(features(q, old, daily, m))
        labels.append(soft_targets(obs))
        info.append(m)
        if not early:
            bag.append((obs, daily, levels, q[:, :, 6]))
    meta = pd.concat(info, ignore_index=True)
    out = torch.from_numpy(np.concatenate(x)), torch.from_numpy(np.concatenate(labels)), meta, bag
    log("built", early, len(meta), out[0].shape)
    return out


def train(x, y, xt, epochs=15):
    mu = x.mean((0, 2), keepdims=True)
    sd = x.std((0, 2), keepdims=True).clamp(min=0.1)
    x = ((x - mu) / sd).clamp(-6, 6)
    xt = ((xt - mu) / sd).clamp(-6, 6)
    net = Net(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0004)
    for epoch in range(epochs):
        loss_sum = 0.0
        net.train()
        for ii in torch.randperm(len(x)).split(256):
            loss = -(net(x[ii]) * y[ii]).sum(2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            loss_sum += loss.detach().item() * len(ii)
        sched.step()
        if epoch in [0, 2, 5, 9, epochs - 1]:
            log("epoch", epoch + 1, loss_sum / len(x))
    net.eval()
    with torch.inference_mode():
        return torch.cat([net(v).exp() for v in xt.split(256)]).numpy()


def test(predicted, truth, meta, bag):
    results = []
    for k in K:
        actual = recover(truth.numpy(), k)
        estimates = recover(predicted, k)
        parts = []
        for obs, err, lvl, med in bag:
            parts.append([gap(paths, k) for paths in (obs, err, lvl, med)])
        go, ge, gl, gm = [np.concatenate(g) for g in zip(*parts, strict=False)]
        for band in D:
            cap = band * STEP
            response = np.minimum(go / cap, 1)
            np.testing.assert_allclose(response, actual[:, band - 1], atol=2e-6)
            pe = np.minimum(ge / cap, 1).mean(1)
            pl = np.minimum(gl / cap, 1).mean(1)
            pn = estimates[:, band - 1, :]
            v = {
                "whole_day": pe,
                "levels": pl,
                "neural": pn,
                "neural_half": 0.5 * (pn + pe),
                "levels_half": 0.5 * (pe + pl),
                "median": gm,
                "hindsight": response,
            }
            scores = {}
            for name, xx in v.items():
                policy = select(xx)
                scores[name] = {
                    "policy": 100 * score(policy, response),
                    "value_rmse_sq": np.mean((response - xx) ** 2, axis=1)
                    if name != "median"
                    else np.full(len(pe), np.nan),
                    "value_pred": 100 * xx.max(1) if name != "median" else np.full(len(pe), np.nan),
                }
            df = report(meta, scores, ["whole_day", "levels", "levels_half"])
            df["hours"] = k / 2
            df["resource"] = cap
            results.append(df)
            log(
                k,
                cap,
                df.query("metric=='policy' and group=='all' and ref=='whole_day'")
                .set_index("method")["mean"]
                .round(3)
                .to_dict(),
            )
    pd.concat(results).to_csv(OUT / "span_results.csv", index=False)
    # Is the estimated containment probability always non-increasing with the band?
    # It is for labels. A separate simplex per band imposes no such restriction across bands.
    for k in K:
        a = recover(predicted, k)
        b = np.diff(a * np.arange(1, B + 1)[None, :, None], axis=1, prepend=0)
        log("nonmonotone > .01", k, np.mean(np.diff(b, axis=1) > 0.01))


if __name__ == "__main__":
    x, y, dev, _ = load_data(True)
    xt, yt, meta, bag = load_data(False)
    p = train(x, y, xt)
    test(p, yt, meta, bag)

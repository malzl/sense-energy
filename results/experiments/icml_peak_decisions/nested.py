"""Exact likelihood for nested spans. Use a dense containment matrix at T=48. One seed as a feasibility check."""

import numpy as np
import pandas as pd
import torch
from compare import gap, report
from matched import outcomes
from peak_spans import Nested as Nested
from spans import OUT, STEP, B, D, K, load_data, log, recover


def fit(x, y, xt, seed, direct=False, epochs=15):
    torch.manual_seed(seed)
    mu = x.mean((0, 2), keepdims=True)
    sd = x.std((0, 2), keepdims=True).clamp(min=0.1)
    x = ((x - mu) / sd).clamp(-6, 6)
    xt = ((xt - mu) / sd).clamp(-6, 6)
    net = Nested(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0004)
    for epoch in range(epochs):
        loss_sum = 0.0
        net.train()
        for ii in torch.randperm(len(x)).split(256):
            z, h = net.distribution(x[ii], False)
            loss = (z - (h * y[ii]).sum((1, 2))).mean() / B
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            loss_sum += loss.detach().item() * len(ii)
        sched.step()
        if epoch in [0, epochs - 1]:
            log("seed", seed, "direct", direct, "epoch", epoch + 1, loss_sum / len(x))
    net.eval()
    with torch.inference_mode():
        pred = torch.cat([net.distribution(v, True) for v in xt.split(256)])
        return pred.numpy()


def evaluate(p, meta, bag):
    results = []
    avg = {}
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(2), 1.0, atol=2e-6)
    for k in K:
        pn = recover(p, k)
        bands = np.diff(pn * np.arange(1, B + 1)[None, :, None], axis=1, prepend=0)
        assert np.diff(bands, axis=1).max() < 2e-6
        parts = []
        for obs, err, lvl, _med in bag:
            parts.append([gap(paths, k) for paths in (obs, err, lvl)])
        go, ge, gl = [np.concatenate(g) for g in zip(*parts, strict=False)]
        for band in D:
            cap = band * STEP
            response = np.minimum(go / cap, 1)
            pe = np.minimum(ge / cap, 1).mean(1)
            pl = np.minimum(gl / cap, 1).mean(1)
            nn = pn[:, band - 1, :]
            preds = dict(
                whole_day=pe,
                levels=pl,
                levels_half=(pe + pl) / 2,
                nested=nn,
                nested_half=(nn + pe) / 2,
            )
            scores = {name: outcomes(v, response) for name, v in preds.items()}
            for name, metrics in scores.items():
                avg.setdefault(name, {})
                for metric, arr in metrics.items():
                    avg[name][metric] = avg[name].get(metric, 0) + arr / (len(K) * len(D))
            df = report(meta, scores, ["whole_day", "levels_half"])
            df["hours"] = k / 2
            df["resource"] = cap
            results.append(df)
            if band == 2:
                log(
                    k,
                    cap,
                    df.query("metric=='policy' and group=='all' and ref=='whole_day'")
                    .set_index("method")["mean"]
                    .round(3)
                    .to_dict(),
                )
    df = report(meta, avg, ["whole_day", "levels_half"])
    df["hours"] = df["resource"] = 0
    results.append(df)
    pd.concat(results).to_csv(OUT / "nested_results.csv", index=False)


if __name__ == "__main__":
    x, y, dev, _ = load_data(True)
    xt, yt, meta, bag = load_data(False)
    p = fit(x, y, xt, 413)
    evaluate(p, meta, bag)
    log("finished")

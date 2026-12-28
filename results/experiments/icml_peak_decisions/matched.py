"""Matched neural controls for the same forecast input, durations, capacity bands and encoder."""

import numpy as np
import pandas as pd
import torch
from compare import gap, report, score, select
from spans import OUT, STEP, B, D, H, K, Net, T, load_data, log, recover


def direct_targets(y):
    # All starts and lengths, up to 12 half hours, all four cumulative capacities.
    v = np.zeros((len(y), B, H, T), np.float32)
    for k in range(1, H + 1):
        v[:, :, k - 1, : T - k + 1] = recover(y.numpy(), k)
    return torch.from_numpy(v.reshape(len(y), B, -1))


def fit(x, y, xt, seed, direct=False, epochs=15):
    torch.manual_seed(seed)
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
            output = net(x[ii], direct)
            if direct == "logits":
                loss = torch.nn.functional.binary_cross_entropy_with_logits(output, y[ii])
            else:
                loss = (
                    (output - y[ii]).square().mean() if direct else -(output * y[ii]).sum(2).mean()
                )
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
        pred = torch.cat([net(v, direct) for v in xt.split(256)])
        if direct == "logits":
            return pred.sigmoid().numpy()
        return (pred if direct else pred.exp()).numpy()


def test_model(p, k, kind):
    if kind == "direct":
        return p.reshape(len(p), B, H, T)[:, :, k - 1, : T - k + 1]
    return recover(p, k)


def outcomes(v, r):
    policy = select(v)
    realized = score(policy, r)
    expected = v.max(1)
    return {
        "policy": 100 * realized,
        "optimism": 100 * (expected - realized),
        "all_window_mse": np.square(v - r).mean(1),
        "optional": 100 * (expected * realized - expected**2 / 2),
    }


def check(learned, meta, bag, filename="matched_results.csv"):
    results = []
    avg = {}
    for k in K:
        pg = {
            name: test_model(p, k, "direct" if "direct" in name else "span")
            for name, p in learned.items()
        }
        parts = []
        for obs, err, lvl, _med in bag:
            parts.append([gap(paths, k) for paths in (obs, err, lvl)])
        go, ge, gl = [np.concatenate(g) for g in zip(*parts, strict=False)]
        for band in D:
            cap = band * STEP
            response = np.minimum(go / cap, 1)
            pe = np.minimum(ge / cap, 1).mean(1)
            pl = np.minimum(gl / cap, 1).mean(1)
            preds = {name: v[:, band - 1, :] for name, v in pg.items()}
            preds.update(whole_day=pe, levels=pl, levels_half=(pe + pl) / 2)
            for name in ["direct", "span"]:
                preds[name + "_half"] = (pe + preds[name]) / 2
            scores = {name: outcomes(v, response) for name, v in preds.items()}
            for name, metrics in scores.items():
                avg.setdefault(name, {})
                for metric, arr in metrics.items():
                    avg[name][metric] = avg[name].get(metric, 0) + arr / (len(K) * len(D))
            df = report(meta, scores, ["whole_day", "levels_half", "direct", "direct_half"])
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
    df = report(meta, avg, ["whole_day", "levels_half", "direct", "direct_half"])
    df["hours"] = df["resource"] = 0
    results.append(df)
    pd.concat(results).to_csv(OUT / filename, index=False)


if __name__ == "__main__":
    x, y, dev, _ = load_data(True)
    xt, yt, meta, bag = load_data(False)
    dy = direct_targets(y)
    log("built direct targets")
    predictions = {}
    for seed in [413, 103, 1709]:
        for label, target in [("direct", dy), ("span", y)]:
            p = fit(x, target, xt, seed, label == "direct")
            xk = {k: test_model(p, k, label)[:, 1, :].copy() for k in K}
            predictions[label + "_" + str(seed)] = xk
            if label not in predictions:
                predictions[label] = p / 3
            else:
                predictions[label] += p / 3
    combined = {key: predictions[key] for key in ["direct", "span"]}
    check(combined, meta, bag)
    # Per-seed check at primary depth and each duration.
    rows = []
    for k in K:
        z = np.concatenate([np.minimum(gap(obs, k) / 0.1, 1) for obs, *_ in bag])
        for method, dd in predictions.items():
            if "_" not in method:
                continue
            u = score(select(dd[k]), z)
            rows.append(
                dict(
                    hours=k / 2,
                    method=method,
                    mean=100 * pd.Series(u).groupby(meta.j).mean().mean(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "seeds.csv", index=False)
    log("finished")

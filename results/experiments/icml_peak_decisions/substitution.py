"""Forecast substitution. Fit on Chronos-3 with issued weather only. Reuse across other forecasts."""

import numpy as np
import pandas as pd
import torch
from compare import MODELS, assemble, cases, gap, report
from matched import outcomes
from nested import Nested
from spans import OUT, B, features, load_data, log, recover

MODELS.update(
    {"chronos2": "chronos2_c8192_none", "base": "base_c32768_none", "weekly": "weekly_analogue"}
)


def fit_once(x, y, seed, direct=False, epochs=15):
    torch.manual_seed(seed)
    mu = x.mean((0, 2), keepdims=True)
    sd = x.std((0, 2), keepdims=True).clamp(min=0.1)
    x = ((x - mu) / sd).clamp(-6, 6)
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

    def predict(x):
        with torch.inference_mode():
            return net.distribution(((x - mu) / sd).clamp(-6, 6), True).numpy()

    return predict


def evaluate(model, predict):
    from collections import defaultdict

    tables = defaultdict(list)
    meta = []
    for m, q, order, obs, old, _scale, _hist in cases(False, model):
        meta.append(m)
        daily = assemble(q, order)
        levels = assemble(q, old.transpose(0, 2, 1).argsort(-1, kind="stable").argsort(-1))
        x = features(q, old, daily, m)
        p = predict(torch.from_numpy(x))
        assert np.isfinite(p).all()
        pe = np.minimum(gap(daily, 8) / 0.1, 1).mean(1)
        pl = np.minimum(gap(levels, 8) / 0.1, 1).mean(1)
        pn = recover(p, 8)[:, 1, :]
        response = np.minimum(gap(obs, 8) / 0.1, 1)
        v = {
            "whole_day": pe,
            "levels": pl,
            "levels_half": 0.5 * (pe + pl),
            "nested": pn,
            "nested_half": 0.5 * (pn + pe),
        }
        for name, xx in v.items():
            tables[name].append(pd.DataFrame(outcomes(xx, response)))
    g = pd.concat(meta, ignore_index=True)
    a = {
        name: pd.concat(parts, ignore_index=True).to_dict("series")
        for name, parts in tables.items()
    }
    out = report(g, a, ["whole_day", "levels_half"])
    out["forecast"] = model
    log(
        model,
        out.query('ref=="whole_day" & group=="all" and metric=="policy"')
        .set_index("method")["mean"]
        .round(4)
        .to_dict(),
    )
    return out


if __name__ == "__main__":
    torch.set_num_threads(3)
    x, y, dev, _ = load_data(True)
    predict = fit_once(x, y, 413)
    out = []
    for name in ["issued temperature", "chronos2", "refitted tree", "meter", "base", "weekly"]:
        out.append(evaluate(name, predict))
        pd.concat(out).to_csv(OUT / "substitution.csv", index=False)
    log("finished")

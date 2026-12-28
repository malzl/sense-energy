"""Small CPU comparison of paired, alternating and refreshed assignments."""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[5]
BASE = ROOT / "results/experiments/icml_comparison"
OUT = BASE / "followup/remedy"
sys.path.insert(0, str(ROOT / "code/scripts/icml_2027"))
PASSES = (4, 16, 64)
SEEDS = (839, 1756, 4820)
SCHEDULES = ("fixed", "alternating", "redraw", "blocks")
TAUS = torch.arange(1, 10) / 10
W = torch.tensor([0.15] + [0.1] * 7 + [0.15])
C = 2 * W.cumsum(0) - W - 1


def load(source):
    if source == "noaa":
        from noaa import load as temperatures

        x, g = temperatures()
        x = x.T.astype("f")
        candidate = np.arange(15, 235)
        step, diff, space = 24, 28, 45
        days = np.arange(253, 364, 2)
        d, j = np.repeat(days, len(x)), np.tile(np.arange(len(x)), len(days))
        scale = np.full(len(x), 100.0)
    else:
        z = np.load(BASE / "overlap" / f"{source}.npz")
        x, g, scale = z["x"], z["g"], z["scale"]
        cutoff = (z["ends"][0] + 15) // 48
        candidate = np.arange(cutoff - 365, cutoff - 8)
        step, diff, space = 48, 14, 23
        d, j = z["day"], z["j"]
    assert (candidate.max() * step + 47) < (d.min() * step - 351)
    pairs = []
    for site, signal in enumerate(x):
        ok = np.isfinite(signal[candidate[:, None] * step + np.arange(-351, 48)]).all(1)
        start = 0
        for day in candidate[:-diff][ok[:-diff] & ok[diff:]]:
            if day >= start:
                pairs.append((site, day))
                start = day + space
    i, start = np.array(pairs).T
    t = start[:, None] + np.array([0, diff])
    train = x[i[:, None, None], t[:, :, None] * step + np.arange(-351, 48)].reshape(-1, 399)
    test = x[j[:, None], d[:, None] * step + np.arange(-351, 48)]
    good = np.isfinite(test).all(1)
    j, d, test = j[good], d[good], test[good]
    if source != "noaa":
        ref = np.load(BASE / "recall" / f"future_{source}_tiny_718_issue_random_future.npz")
        for a, b in [
            (ref["day"], t),
            (ref["site"], i),
            (ref["future_j"], j),
            (ref["future_day"], d),
        ]:
            np.testing.assert_array_equal(a, b)
    return train, test, scale[j], d, j, g[j]


def arrays(raw):
    a = torch.tensor(raw, dtype=torch.float)
    # Both tasks see the same 336 observations. Only the update sees the next 15.
    ref = a[:, :336]
    mu = ref.mean(1, keepdim=True)
    s = ref.std(1, correction=0, keepdim=True).clamp(min=1e-4)
    z = (a - mu) / s
    x = torch.zeros((len(a), 2, 352))
    x[:, :, :336] = z[:, None, :336]
    x[:, 1, 336:351] = z[:, 336:351]
    x[:, 1, 351] = 1.0
    return x, z[:, 351:], s


def assignments(initial, epoch, seed, regime):
    rng = np.random.default_rng([seed, epoch, 732])
    if regime == "fixed":
        z = initial
    elif regime == "alternating":
        z = initial ^ (epoch % 2)
    elif regime == "redraw":
        z = initial if epoch == 0 else rng.integers(0, 2, len(initial))
    else:
        z = initial ^ ((epoch // 2) % 2)
    result = np.stack((z, 1 - z), axis=1).ravel()
    assert result.sum() == len(initial)
    return torch.as_tensor(result)


@torch.inference_mode()
def evaluate(net, x, y, s, scale):
    scores = []
    net.eval()
    for pos in range(0, len(y), 512):
        sl = slice(pos, pos + 512)
        quant = net(x[sl]).reshape(-1, 2, 48, 9).sort(-1)[0]
        cr = (((y[sl, None, :, None] - quant).abs() - quant * C) * W).sum(-1).mean(-1)
        scores.append((cr * s[sl]).numpy() * 100 / scale[sl, None])
    a = np.concatenate(scores)
    assert np.isfinite(a).all() and (a >= 0).all()
    return a


def fit(train, test, scale, seed, schedule):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(352, 128), nn.ReLU(), nn.Linear(128, 432))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    x, y, _ = train
    initial = np.random.default_rng(seed).integers(0, 2, len(y) // 2)
    out = {}
    for epoch in range(max(PASSES)):
        net.train()
        task = assignments(initial, epoch, seed, schedule)
        order = np.random.default_rng([seed, epoch, 491]).permutation(len(y) // 2)
        it = torch.tensor((2 * order[:, None] + np.arange(2)).ravel())
        for batch in it.split(128):
            q = net(x[batch, task[batch]]).view(-1, 48, 9)
            err = y[batch, :, None] - q
            loss = 2 * torch.maximum(TAUS * err, (TAUS - 1) * err).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if epoch + 1 in PASSES:
            out[epoch + 1] = evaluate(net, *test, scale)
    return out


if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.nice(0) >= 10
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    allrows = []
    for source in sys.argv[1:] or ("sense", "uci", "noaa"):
        a, b, scale, days, j, g = load(source)
        print(source, len(a), len(b), flush=True)
        train, test = arrays(a), arrays(b)
        for seed in SEEDS:
            start = time.monotonic()
            for schedule in SCHEDULES:
                scores = fit(train, test, scale, seed, schedule)
                # Select checkpoint by mean score on the first quarter of later calendar days.
                split = days.min() + (days.max() - days.min() + 1) // 4
                before, after = days < split - (2 if source == "noaa" else 1), days >= split
                pick = min(PASSES, key=lambda e: scores[e][before].mean())
                for e, v in scores.items():
                    allrows.append(
                        dict(
                            data=source,
                            seed=seed,
                            regime=schedule,
                            epoch=e,
                            train_days=len(a),
                            later_days=len(v),
                            series=len(np.unique(j)),
                            validation_days=before.sum(),
                            evaluation_days=after.sum(),
                            validation=v[before].mean(),
                            evaluation=v[after].mean(),
                            picked=e == pick,
                            early=v[:, 0].mean(),
                            updated=v[:, 1].mean(),
                            later=v.mean(),
                        )
                    )
            print(source, seed, round(time.monotonic() - start, 1), flush=True)
    out = "mlp.csv" if len(sys.argv) == 1 else f"mlp_{sys.argv[1]}.csv"
    pd.DataFrame(allrows).to_csv(OUT / out, index=False)

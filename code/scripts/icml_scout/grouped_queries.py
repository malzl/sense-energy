"""Direct transform versus multivariate aggregation in the released Chronos-3 Base.
Exploratory. Aggregate outputs only. Never transfer clinical records to a model service.
"""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import Chronos3Pipeline

os.environ["HF_HUB_OFFLINE"] = "1"
if os.getenv("CUDA_VISIBLE_DEVICES") != "0":
    raise ValueError("This screen requires physical GPU 0 only.")
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/icml_scout/tomography"
V2 = ROOT / "results/experiments/hospital_forecast_v2"
HUB = Path.home() / ".cache/huggingface/hub"
SNAP = {"base": "models--amazon--chronos-3-base/snapshots/82143e8cca0640097599f53020829e66423e1f20"}

DEST = OUT.parent / "count_pilot"
DEST.mkdir(exist_ok=True)
torch.set_num_threads(1)
torch.manual_seed(42)


def sense(limit):
    c = pd.read_parquet(OUT / "cache/base_c8192_test/cases.parquet")
    f = np.load(V2 / "panel.npz")
    y, hist = f["y"], f["hist"]
    first, last, j = [c[k].to_numpy() for k in ("first", "last", "j")]
    obs = y[first[:, None] + np.arange(48), j[:, None]]
    full = np.isfinite(obs).all(1)
    donors = {}
    for _, g in c.loc[full].groupby("j"):
        idx = g.sort_values("first").index.to_numpy()
        end = first[idx] + 47
        for i, k in zip(idx, np.searchsorted(end, last[idx], side="right"), strict=True):
            if k >= 64:
                donors[i] = idx[k - 64 : k]
    a = np.array(sorted(donors))
    if limit:
        a = a[np.linspace(0, len(a) - 1, limit).astype(int)]
    d = np.stack([donors[i] for i in a])
    assert np.all(first[d] + 47 <= last[a, None])
    u = np.quantile(obs[d].reshape(len(a), -1), [0.5, 0.8, 0.9, 0.95], axis=1).T
    t = last[a, None] + np.arange(-8191, 1)
    x = hist[t.clip(min=0), j[a, None]]
    x[t < np.argmax(np.isfinite(y), axis=0)[j[a], None]] = np.nan
    return x, obs[a], u, 15


def tasks():
    yield "sense", sense(2048)
    for p in sorted((OUT.parent / "public/data").glob("*.npz")):
        z = np.load(p)
        x, y = z["ctx"], z["y"]
        good = np.isfinite(y).all(1) & (np.isfinite(x).sum(1) >= y.shape[1])
        a = np.flatnonzero(good)
        if not len(a):
            print(p.stem, "no complete cases")
            continue
        a = a[np.linspace(0, len(a) - 1, min(len(a), 192)).round().astype(int)]
        u = np.nanquantile(x[a], [0.5, 0.8, 0.9, 0.95], axis=1).T
        yield p.stem, (x[a], y[a], u, 0)


@torch.inference_mode()
def run():
    pipe = Chronos3Pipeline.from_pretrained(
        str(HUB / SNAP["base"]), device_map="cuda", dtype=torch.bfloat16
    )
    model = pipe.model.eval()
    levels = np.asarray(pipe.quantiles)
    weights = np.diff(np.r_[0, (levels[1:] + levels[:-1]) / 2, 1])
    factor = 2 * np.cumsum(weights) - weights - 1

    def loss(q, y):
        s = np.sort(q.astype(float), axis=-1)
        return ((np.abs(s - y[..., None]) - factor * s) * weights).sum(-1)

    def forward(x, n, offset, h, group):
        b, m, t = x.shape
        mask = torch.zeros(1, 1, n * 16, device="cuda")
        mask[:, :, offset : offset + h] = 1.0
        ids = torch.arange(b, device="cuda").repeat_interleave(m) if group else None
        a = model(
            context=x.reshape(-1, t),
            num_output_patches=n,
            group_ids=ids,
            aggregation_mask=mask.expand(b * m, 1, -1),
        )
        s = a.aggregate_preds[:, 0, 0].float().reshape(b, m, -1).cpu().numpy()
        return np.clip(s / h, 0, 1)

    out = []
    t0 = time.time()
    for task, (x, y, u, offset) in tasks():
        h = y.shape[1]
        n = (offset + h + 15) // 16
        losses = []
        for i in range(0, len(x), 24):
            sl = slice(i, i + 24)
            xx = torch.tensor(x[sl], device="cuda", dtype=torch.float32)[:, None]
            # Evaluate the indicator on the original input scale, with ties excluded.
            hit = np.where(np.isfinite(x[sl, None, :]), x[sl, None, :] > u[sl, :, None], np.nan)
            z = torch.as_tensor(hit, device="cuda", dtype=torch.float32)
            actual = (y[sl, None, :] > u[sl, :, None]).mean(-1)
            single = forward(z, n, offset, h, False)
            joint = forward(torch.cat([xx, z], 1), n, offset, h, True)[:, 1:]
            multi = forward(z, n, offset, h, True)
            # Same lagged indicator at four thresholds, no original series.
            ll = np.stack([loss(q, actual) for q in [single, multi, joint]], axis=-1)
            assert np.isfinite(ll).all()
            losses.append(ll)
        scores = np.concatenate(losses)
        for k, r in enumerate([0.5, 0.8, 0.9, 0.95]):
            out.append(
                dict(
                    task=task,
                    n=len(x),
                    horizon=h,
                    threshold=r,
                    **dict(zip(["single", "multi", "joint"], scores[:, k].mean(0), strict=True)),
                )
            )
        pd.DataFrame(out).to_csv(DEST / "grouped.csv", index=False)
        print(task, len(x), scores.mean((0, 1)).round(5), round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    run()

"""Run local Chronos-3 Base on held-out public contexts only. No private inputs."""

import math
import os
import time
from pathlib import Path

import numpy as np
from fresh import batches

TEMP = Path(os.environ.get("PFN_PUBLIC", "/tmp/sense_reconciliation_public_1217.npz"))
LEVELS = np.array(
    [
        0.005,
        0.01,
        0.02,
        0.05,
        0.1,
        0.15,
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
        0.45,
        0.5,
        0.55,
        0.6,
        0.65,
        0.7,
        0.75,
        0.8,
        0.85,
        0.9,
        0.95,
        0.98,
        0.99,
        0.995,
    ]
)


def expand(x, M):
    return np.concatenate(
        [x, x @ M.T, np.stack([x[..., g.astype(bool)].max(-1) for g in M], axis=-1)], axis=-1
    )


def percentiles(y, q, lv=LEVELS):
    # Invert piecewise-linear quantiles with constant tails. Ties use a deterministic rank later.
    k = (q < y[..., None]).sum(-1, keepdims=True).clip(1, len(lv) - 1)
    a = np.take_along_axis(q, k - 1, -1)[..., 0]
    b = np.take_along_axis(q, k, -1)[..., 0]
    t = np.divide(y - a, b - a, out=np.zeros_like(y, dtype=float), where=b > a).clip(0, 1)
    return lv[k[..., 0] - 1] * (1 - t) + lv[k[..., 0]] * t


def historical(ctx, m):
    b, w = ctx.shape
    assert w > 18 * m
    ends = w - m * np.arange(16, -1, -1)
    x = np.arange(w)[None, :] - w + ends[:, None]
    data = np.where(x[None] >= 0, ctx[:, x.clip(min=0)], np.nan)
    assert np.array_equal(data[:, -1], ctx)
    for k, i in enumerate(ends):
        assert np.array_equal(data[:, k, -i:], ctx[:, :i])
    return data.reshape(-1, w).astype("f")


def run():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    from chronos import Chronos3Pipeline
    from path_model import masks

    torch.set_num_threads(2)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.13, 0)
    snap = (
        Path.home()
        / ".cache/huggingface/hub/models--amazon--chronos-3-base/snapshots/82143e8cca0640097599f53020829e66423e1f20"
    )
    pipe = Chronos3Pipeline.from_pretrained(str(snap), device_map="cuda:0", dtype=torch.bfloat16)
    pipe.model.eval()
    lv = np.array(pipe.quantiles)
    idx = np.abs(lv[None, :] - LEVELS[:, None]).argmin(-1)
    np.testing.assert_allclose(lv[idx], LEVELS)
    start = time.monotonic()
    outdata = {}
    for task, ctx, y, season, fam in batches():
        b, m = y.shape
        M = masks(m)
        patches = math.ceil(m / 16)
        mask = torch.from_numpy(np.pad(M, ((0, 0), (0, patches * 16 - m)))).float().to("cuda:0")
        context = historical(ctx, m)
        rows = []
        for i in range(0, len(context), 32):
            x = torch.from_numpy(context[i : i + 32]).to("cuda:0")
            with torch.inference_mode():
                out = pipe.model(
                    context=x,
                    num_output_patches=patches,
                    aggregation_mask=mask[None].expand(len(x), -1, -1),
                )
                q = out.quantile_preds[:, idx, :m].transpose(1, 2).float()
                a = out.aggregate_preds[..., idx].float()
                rows.append(torch.cat([q, a[:, :, 0], a[:, :, 1]], dim=1).cpu().numpy())
            time.sleep(0.007)
        pred = np.sort(np.concatenate(rows).reshape(b, 17, m + 2 * len(M), len(idx)), axis=-1)
        assert np.isfinite(pred).all()
        old = expand(ctx[:, -16 * m :].reshape(b, 16, m), M)
        outdata[task + "__past"] = percentiles(old, pred[:, :-1]).astype("f")
        outdata[task + "__current"] = pred[:, -1]
        print(
            task,
            b,
            m,
            round(time.monotonic() - start, 1),
            torch.cuda.max_memory_allocated() // 2**20,
            flush=True,
        )
    with TEMP.open("xb") as f:
        np.savez(f, **outdata)


if __name__ == "__main__":
    run()

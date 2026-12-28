"""Ask for maximum absolute movement inside each contiguous study interval."""

import os
import time

import numpy as np
import pandas as pd
import torch
from forecast import load, runbatch
from panel import CACHE, RESULT, inputs


@torch.inference_mode()
def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    torch.set_num_threads(1)
    torch.manual_seed(729)
    t = time.monotonic()
    ctx = inputs("sense", full=True)
    mask = np.load(CACHE / "masks.npy")[
        ~pd.read_csv(CACHE / "masks.csv").kind.str.startswith("held").to_numpy()
    ]
    edge = mask[:, 1:] & mask[:, :-1]
    use = edge.sum(1) == (mask.sum(1) - 1)
    inc_mask = np.pad(edge[use], ((0, 0), (1, 0)))
    model, lev = load("base")
    al = np.load(CACHE / "agg_levels.npy")
    idx = np.array([np.argmin(abs(z - lev)) for z in al])
    np.testing.assert_array_equal(lev[idx], al)
    n = len(ctx["ids"])
    out = np.zeros((n, len(mask), len(idx)), np.float32)
    for i in range(0, n, 32):
        sl = slice(i, i + 32)
        x = torch.tensor(ctx["ctx"][sl], dtype=torch.float32, device="cuda")
        diff = torch.diff(x, dim=1, prepend=torch.full_like(x[:, :1], torch.nan)).abs()
        _, a = runbatch(model, "base", diff, 48, 15, lev, inc_mask)
        out[sl, use] = a[:, :, 1, idx].clamp(min=0).cpu().numpy()
        if i % 2048 == 0:
            print(i, round(time.monotonic() - t, 1), flush=True)
    assert np.isfinite(out).all()
    with np.load(RESULT / "base/sense_full.npz") as f:
        np.testing.assert_array_equal(f["ids"], ctx["ids"])
        peak = f["abs_max"][:, idx]
        print(
            "relative absolute discrepancy",
            np.abs(peak - out[:, mask.all(1)][:, 0]).mean() / peak.mean(),
        )
    dest = RESULT / "base" / "full_increment.npy"
    tmp = dest.with_suffix(".partial.npy")
    np.save(tmp, out)
    tmp.replace(dest)
    print(n, round(time.monotonic() - t, 1))


if __name__ == "__main__":
    main()

"""Generate development pairs. No test series, labels or features enter this script."""

import gc
import hashlib
import os
import time

import numpy as np
import pandas as pd
import torch
from forecast import load, runbatch
from panel import HUB, RESULT

HORIZONS = [(12, 0), (48, 0), (48, 15), (96, 0), (168, 0), (288, 0)]
LEVELS = np.array([0.05, 0.10, 0.25, 0.5, 0.75, 0.9, 0.95])
BANK = RESULT / "train"
STEPS = 384


def yearly():
    p = (
        HUB
        / "datasets--autogluon--chronos_datasets/snapshots/eeecad0b82a8c237e212ce6f8d1abecb513e2cec/m4_hourly/train-00000-of-00001.parquet"
    )
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == "ecf702e63a3ebfd5b0866cec8c2448fcc9fc5a52584480885a5142d34061d36f"
    )
    y = pd.read_parquet(p).target
    assert len(y) == 414
    return list(y.to_numpy())


def simulate(n, t, rng):
    # Independent series. Random regime persistence, frequencies, trend and innovation tails.
    fam = rng.integers(0, 6, (n, 1))
    period = rng.choice([6, 7, 12, 24, 48, 96, 168], (n, 1))
    phase = (rng.random((n, 1)) + np.arange(t) / period) % 1
    season = np.cos(2 * np.pi * phase) + 0.35 * np.cos(4 * np.pi * phase)
    season = np.where(fam == 1, (phase - 0.5) * rng.choice([-3.0, 3.0], (n, 1)), season)
    innov = rng.normal(size=(n, t))
    heavy = rng.standard_t(3, size=(n, t)) / np.sqrt(3.0)
    innov = np.where(fam == 2, heavy, innov)
    phi = np.where(fam == 3, rng.uniform(0.97, 0.999, (n, 1)), rng.uniform(-0.35, 0.96, (n, 1)))
    ar = innov.copy()
    for i in range(1, t):
        ar[:, i] = ar[:, i - 1] * phi[:, 0] + innov[:, i] * np.sqrt(1.0 - phi[:, 0] ** 2)
    switches = (rng.random((n, t)) < rng.uniform(0.004, 0.08, (n, 1))).cumsum(1) % 2
    z = rng.uniform(0.0, 1.8, (n, 1)) * season + rng.uniform(0.08, 1.2, (n, 1)) * ar
    z += np.where(fam == 0, rng.uniform(1.0, 4.0, (n, 1)) * switches, 0)
    z += rng.uniform(-0.002, 0.002, (n, 1)) * np.arange(t)
    z = np.where(fam == 4, rng.poisson(np.exp(np.clip(z, -4, 4)) * 0.5), z)
    z = np.where(fam == 5, np.maximum(0, z), z)
    z += np.where((fam < 4) & (rng.random((n, 1)) < 0.75), 5.0, 0.0)
    return z.astype("float32"), fam.ravel()


def pairs(h, gap, val, n=1024):
    rng = np.random.default_rng(1160 + 17 * h + gap + 10000 * val)
    t = STEPS + gap + h
    y = yearly()
    ns = n // 2
    z, fam = simulate(ns, t, rng)
    idx = rng.integers(366, 414, n - ns) if val else rng.integers(0, 366, n - ns)
    m = np.empty((len(idx), t), dtype=np.float32)
    for k, i in enumerate(idx):
        b = rng.integers(0, len(y[i]) - t + 1)
        m[k] = y[i][b : b + t]
    bank = np.concatenate([m, z])
    assert np.isfinite(bank).all()
    return bank[:, :STEPS], bank[:, -h:], np.r_[np.full(len(idx), -1), fam]


@torch.inference_mode()
def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    torch.set_num_threads(1)
    torch.manual_seed(616)
    BANK.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    for name in ("chronos2", "base", "timestral"):
        model, levels = load(name)
        ix = np.array([np.argmin(abs(levels - z)) for z in LEVELS])
        np.testing.assert_allclose(levels[ix], LEVELS)
        for h, gap in HORIZONS:
            out = BANK / f"{name}_{h}_{gap}.npz"
            if out.exists():
                continue
            tr = pairs(h, gap, False, 1280)
            va = pairs(h, gap, True, 256)
            x, y, kind = [np.concatenate([a, b]) for a, b in zip(tr, va, strict=True)]
            pred = []
            for lo in range(0, len(x), 64):
                hist = torch.as_tensor(x[lo : lo + 64], device="cuda")
                delta = torch.diff(hist, dim=1, prepend=torch.full_like(hist[:, :1], torch.nan))
                q, _ = runbatch(model, name, torch.cat([hist, delta]), h, gap, levels)
                pred.append(torch.stack(q[..., ix].chunk(2)).cpu().numpy())
            q, qd = np.concatenate(pred, axis=1)
            assert np.isfinite(q).all() and np.isfinite(qd).all()
            tmp = out.with_suffix(".partial.npz")
            np.savez(
                tmp,
                ctx=x,
                y=y,
                kind=kind,
                q=q,
                qd=qd,
                levels=LEVELS,
                gap=gap,
                valid=np.arange(len(y)) >= len(tr[0]),
            )
            tmp.replace(out)
            print(name, h, gap, len(y), round(time.monotonic() - t, 1), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

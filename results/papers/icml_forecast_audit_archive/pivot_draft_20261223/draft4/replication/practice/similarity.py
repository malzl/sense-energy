"""Gradient similarity between forecast origins, from the pretrained weights alone.

For a sample of training targets, the inner product between the gradient of the score at origin t and the
gradient of the training loss at the training origin s, each coordinate divided by the root of the second
moment of a batch gradient, as Adam does. Its ratio to the value at s predicts the share of optimism that
is left at t. No fine-tuned weights enter. Fixed in advance: 128 targets, this scaling as the main version,
the plain inner product as a check.

    CUDA_VISIBLE_DEVICES=0 python -u similarity.py bolt_tiny     # or c2
"""

import os
import sys
import time

import design as D
import numpy as np
import torch
import update_grid as ug
from transfer import crps

N, BATCH = 128, {"bolt_tiny": 32, "c2": 256}
ORIGINS = list(range(16, -1, -1))  # readings missing, 16:00 to midnight
OUT = D.OUT / "similarity"


def row(x, miss):
    h = torch.full((1, D.END), torch.nan, device=x.device)
    h[:, miss:] = x[:, : D.END - miss]
    y = torch.full((1, 64), torch.nan, device=x.device)
    y[:, miss : miss + D.H] = x[:, D.END :]
    return h, y


def main(name):
    import forecast_transfer as ft

    OUT.mkdir(parents=True, exist_ok=True)
    net = ug.build(name).eval()
    params = [p for p in net.parameters() if p.requires_grad]

    def grad(loss):
        return torch.autograd.grad(loss, params, allow_unused=True)

    for src in D.SOURCES:
        path = OUT / f"{name}-{src}.npz"
        if path.exists():
            continue
        tic = time.monotonic()
        raw, scale, *_ = ft.ordered(src)
        x = torch.tensor(raw.reshape(-1, 399), dtype=torch.float32, device="cuda")
        sc = scale.repeat(2)
        pick = np.random.default_rng(881209).permutation(len(x))[:N]
        dots = np.zeros((2, N, 17, 2))
        for a, s in enumerate((D.LAG, 0)):
            first, second = [torch.zeros_like(p) for p in params], [torch.zeros_like(p) for p in params]
            for i in pick:
                h, y = row(x[i : i + 1], s)
                for f, q, g in zip(first, second, grad(ug.predict(net, name, h, y)), strict=True):
                    if g is not None:
                        f += g.float() / N
                        q += g.float() ** 2 / N
            root = [(f**2 + (q - f**2).clamp_min(0) / BATCH[name]).sqrt() + 1e-12 for f, q in zip(first, second, strict=True)]
            del first, second
            for k, i in enumerate(pick):
                h, y = row(x[i : i + 1], s)
                g = grad(ug.predict(net, name, h, y))
                scaled = [None if b is None else b.float() / r for b, r in zip(g, root, strict=True)]
                for t, m in enumerate(ORIGINS):
                    q = ug.predict(net, name, row(x[i : i + 1], m)[0])[:, :, m : m + D.H]
                    b = grad(crps(q, x[i : i + 1, D.END :])[0] * 100 / float(sc[i]))
                    use = [(u.float(), v.float(), w) for u, v, w in zip(b, g, scaled, strict=True) if u is not None and v is not None]
                    dots[a, k, t] = torch.stack([sum((u * w).sum() for u, _, w in use), sum((u * v).sum() for u, v, _ in use)]).tolist()
            del root
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f, dots=dots, pick=pick, origins=ORIGINS)
        path.with_suffix(".tmp").replace(path)
        m = dots.mean(1)
        for a, label in enumerate(("trained 16:30", "trained midnight")):
            own = 1 if a == 0 else 16
            print(name, src, label, "share kept:", np.round(100 * m[a, :, 0] / m[a, own, 0]).astype(int).tolist(), flush=True)
        print(round(time.monotonic() - tic), "s", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.2)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        main(sys.argv[1])
    print("DONE", flush=True)

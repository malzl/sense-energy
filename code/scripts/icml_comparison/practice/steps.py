"""What one target contributes to its own loss, right after its update and some updates later.

A check of the first-order estimate. Chronos-Bolt Tiny after one pass at the earlier origin. The next batch is
applied once in full and once with one of its targets masked out of the loss. Training then goes on with the
same batches. The difference between the two losses of that target is its contribution, measured directly.

    CUDA_VISIBLE_DEVICES=0 python -u steps.py [source ...]
"""

import os
import sys
import time

import clipping as C
import gradients as G
import numpy as np
import torch

P, tr = G.P, G.tr
AFTER = (0, 1, 2, 5, 10, 20, 40)  # further updates before the losses are compared
N = 24


def one(eng, probe, src):
    tic = time.monotonic()
    net, opt = probe.net, eng.opt
    x, sc, *_ = P.on_gpu(src)
    train, _, _, seed = tr.split(len(x), 0, 0)
    rows = G.batches("bolt", False, x, train, seed)
    nb = rows.shape[1]
    flat = rows.reshape(-1, C.BATCH, 415)
    first = tr.order(train, seed, 64)[nb]  # the first batch of the second pass
    pick = np.random.default_rng(881210).permutation(first[first >= 0])[:N]
    eng.reset(seed)

    def update(b):
        net.train()
        eng.batch.copy_(b)
        eng.graph.replay()

    for b in flat[:nb]:
        update(b)
    state = [t for s in opt.state.values() for t in s.values()] + [p.data for p in net.parameters()] + list(net.buffers())
    keep = [t.clone() for t in state]

    def restore():
        for t, k in zip(state, keep, strict=True):
            t.copy_(k)

    def score(i):
        net.eval()
        with torch.no_grad():
            return [probe.score(x[i : i + 1], m, float(sc[i])).item() for m in (15, 0)]

    def path(b, watch):
        """Losses of the watched targets after the batch and after further updates."""
        restore()
        update(b)
        out = {0: [score(i) for i in watch]}
        for k in range(1, max(AFTER) + 1):
            update(flat[nb + k])
            if k in AFTER:
                out[k] = [score(i) for i in watch]
        return np.array([out[k] for k in AFTER])

    full = path(flat[nb], pick)
    seen = np.zeros((N, len(AFTER), 2))
    for j, i in enumerate(pick):
        b = flat[nb].clone()
        b[int(np.flatnonzero(first == i)[0]), 351:] = torch.nan
        seen[j] = path(b, [i])[:, 0] - full[:, j]
    restore()  # prediction from the state before the update
    net.eval()
    beta1, beta2 = opt.param_groups[0]["betas"]
    c, k = probe.clip(flat[nb][None]), nb + 1
    update(flat[nb])
    root = [(opt.state[p]["exp_avg_sq"] / (1 - beta2**k)).sqrt().float() + 1e-8 for p in probe.params]
    restore()
    net.eval()
    dots = probe.products(x[pick], sc[pick], root)[:, :, 1]
    whole = eng.rate * c / C.BATCH * dots  # total contribution of the gradient to all later updates
    now = whole * (1 - beta1) / (1 - beta1**k)  # part applied by this update
    tr.save(G.OUT / f"steps-{src}.npz", seen=seen, now=now, whole=whole, after=AFTER, clip=c, pick=pick, batches=nb)
    print(src, "clip", round(c, 4), "batches", nb)
    for o, label in enumerate(("training origin", "later origin")):
        print(" ", label, "right after the update: first order", f"{now[:, o].mean():.2e}", "measured", f"{seen[:, 0, o].mean():.2e}",
              "correlation", round(np.corrcoef(now[:, o], seen[:, 0, o])[0, 1], 2),
              "| whole contribution", f"{whole[:, o].mean():.2e}", "share measured after", AFTER[1:],
              np.round(seen[:, 1:, o].mean(0) / whole[:, o].mean(), 2).tolist())
    print(round(time.monotonic() - tic, 1), "s", flush=True)


def main(sources):
    eng = G.engine("bolt", False)
    probe = G.Probe("bolt", eng, False)
    for src in sources:
        one(eng, probe, src)


if __name__ == "__main__":
    os.umask(0o077)
    tr.prepare()
    torch.cuda.set_per_process_memory_fraction(0.15)
    main(sys.argv[1:] or ["sense", "uci"])
    print("DONE", flush=True)

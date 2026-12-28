"""Clipping of the batch that held each sampled target, for the estimates in gradient_report.py.

gradients.py stores the mean clipping factor over three batches of a pass. A target with a large gradient sits
in a batch that is clipped harder, so the product of the two means overstates what such targets contribute.
This replays the same fits and stores, for every sampled target and snapshot, the factor of its own batch
divided by the number of rows over which the loss of that batch averages. Written on 22 December, 20:45 UTC,
after the first estimates for Chronos-Bolt Tiny had been seen. gradient_report.py gives both versions.

    CUDA_VISIBLE_DEVICES=0 python -u clipping.py bolt        # or t0, t3
"""

import os
import sys
import time

import gradients as G
import numpy as np
import torch
import turns

P, tr = G.P, G.tr
BATCH = 128


def places(train, seed, pick):
    """Batch of every sampled target in each of the 16 passes, and the number of targets in every batch."""
    ids = tr.order(train, seed, 64)
    ids = ids[: len(ids) // 4].reshape(16, -1, BATCH)
    hit = ids[:, None] == pick[None, :, None, None]  # passes x targets x batches x rows
    assert (hit.sum((2, 3)) == 1).all()
    return hit.any(3).argmax(2), (ids >= 0).sum(2)


def main(name):
    for daily in (False, True):
        todo = [s for s in P.SOURCES if (s in P.DAILY) == daily and (G.OUT / f"{name}-{s}.npz").exists()]
        todo = [s for s in todo if not (G.OUT / f"clip-{name}-{s}.npz").exists()]
        if not todo:
            continue
        eng = G.engine(name, daily)
        probe = G.Probe(name, eng, daily)
        for src in todo:
            tic = time.monotonic()
            x, sc, *_ = P.on_gpu(src)
            train, _, _, seed = tr.split(len(x), 0, 0)
            with np.load(G.OUT / f"{name}-{src}.npz") as f:
                pick, saved, mean = f["pick"], f["cr"], f["clip"]
                assert np.array_equal(f["train"], train) and tuple(f["at"]) == G.AT
            rows = G.batches(name, daily, x, train, seed)
            where, count = places(train, seed, pick)
            # the row that holds a target must carry its readings
            b = rows[0, where[0, 0]]
            h, w = (7 if daily else 48), {"bolt": None}.get(name, 64 if daily else 352)
            y = b[:, 351:] if w is None else b[:, w : w + h]
            y = y[y.isfinite().sum(1) == h]
            y = y[y.isfinite()].reshape(-1, h)
            assert (y == x[pick[0], -h:]).all(1).any()
            eng.reset(seed)
            out, raw = [], []
            for ep in range(17):
                if ep in G.AT:
                    probe.net.eval()
                    k = min(ep, 15)
                    c = np.array([probe.clip(rows[k, [j]]) for j in range(rows.shape[1])])
                    n = np.full(len(c), BATCH) if name == "bolt" else count[k]  # the native loss averages over all rows
                    out.append((c / n)[where[k]])
                    raw.append(c)
                if ep == 16:
                    break
                probe.net.train()
                for b in rows[ep]:
                    eng.batch.copy_(b)
                    eng.graph.replay()
            end = G.losses(name, daily, eng, x, sc)
            off = np.abs(end - saved[-1]).max() / saved.mean()
            assert off < 0.02, off
            np.testing.assert_allclose([r[:3].mean() for r in raw], mean, rtol=0.02)  # the factors stored first
            tr.save(G.OUT / f"clip-{name}-{src}.npz", factor=np.stack(out), clip=np.stack(raw), pick=pick, drift=off)
            print(name, src, "largest difference from the first run", f"{off:.1e}", "clip", np.round(raw[1], 4).tolist(),
                  round(time.monotonic() - tic, 1), "s", flush=True)
            turns.pause()
        del eng, probe
        torch.cuda.empty_cache()


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "bolt":
        tr.prepare()
        torch.cuda.set_per_process_memory_fraction(0.15)
    main(sys.argv[1])
    print("DONE", flush=True)

"""Recheck the raw forward comparison with the packaged Chronos-3 predictor.
All calls use a single date. Even the default cross-series option cannot see later dates.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from chronos import Chronos3Pipeline
from data import OUT, dataset
from pilot import LEVELS, WEIGHTS, clock


def select(d):
    dt = d["day"]
    rng = np.random.default_rng(90731)
    days = np.unique(dt[d["fold"] == 2])
    ix = np.zeros((32, 16), int)
    for i, day in enumerate(days[np.linspace(0, len(days) - 1, len(ix)).round().astype(int)]):
        pos = np.flatnonzero((dt == day) & (d["fold"] == 2))
        ix[i] = rng.choice(pos, 16, replace=False)
    assert np.unique(ix).size == ix.size and np.all(np.ptp(dt[ix], axis=1) == 0)
    return ix


def cases(d, ix, arm):
    ct = d["ctx"]
    items = []
    for j in ix:
        v = d["X"][j]
        info = dict(target=v[0, :ct])
        if arm:
            pc = {}
            fc = {}
            for i, c in enumerate(arm):
                z = (
                    v[int(c)]
                    if c != "8"
                    else np.random.default_rng(93000 + int(j)).normal(size=v.shape[1]).astype("f")
                )
                pc["cov" + str(i)] = z[:ct]
                fc["cov" + str(i)] = z[ct:]
            info.update(past_covariates=pc, future_covariates=fc)
        items.append(info)
    return items


def run(pipe, d, ix, arm, mode, cap=0):
    dest = OUT / f"pipeline_{mode}_{arm or 'none'}.npz"
    y = d["X"][:, 0, d["ctx"] :]
    qi = [pipe.quantiles.index(round(float(q), 3)) for q in LEVELS]
    params = dict(
        joint={},
        independent=dict(cross_learning=False),
        raw=dict(
            cross_learning=False,
            context_upsampling=False,
            symmetric_averaging=False,
            clip_nonnegative=False,
            snap_integers=False,
        ),
    )
    if dest.exists():
        with np.load(dest) as saved:
            out = list(saved["score"])
    else:
        out = []
    start = time.monotonic()
    begin = len(out)
    for pos in ix[len(out) : cap or None]:
        if os.environ.get("CUDA_VISIBLE_DEVICES") == "0":
            clock()
        q = pipe.predict(cases(d, pos, arm), prediction_length=y.shape[1], **params[mode])
        pred = torch.stack(q)[:, 0, qi].float().cpu().numpy()
        err = y[pos, None, :] - pred
        loss = 2 * ((err * LEVELS[:, None] + np.maximum(0, -err)).mean(-1) * WEIGHTS).sum(-1)
        vals = 100 * loss / d["scale"][pos]
        assert np.isfinite(vals).all()
        out.append(vals)
        rows = ix[: len(out)]
        mt = dest.with_suffix(".partial.npz")
        np.savez_compressed(
            mt,
            score=np.stack(out),
            ix=rows,
            day=d["day"][rows],
            site=d["site"][rows],
            group=d["group"][rows],
        )
        mt.replace(dest)
        if len(out) == 1 or len(out) % 8 == 0:
            print(
                mode,
                arm,
                len(out),
                np.mean(out),
                round(time.monotonic() - start, 1),
                "sec for",
                len(out) - begin,
                flush=True,
            )


if __name__ == "__main__":
    os.umask(0o077)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    if gpu:
        assert torch.cuda.device_count() == 1
        torch.cuda.set_per_process_memory_fraction(0.13)
        clock()
    else:
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    src = (
        Path.home()
        / ".cache/huggingface/hub/models--amazon--chronos-3-base/snapshots/82143e8cca0640097599f53020829e66423e1f20"
    )
    p = Chronos3Pipeline.from_pretrained(
        str(src), device_map="cuda" if gpu else "cpu", dtype=torch.float32
    )
    d = dataset("sparse", 21)
    ix = select(d)
    print(torch.get_num_threads(), "threads", len(np.unique(d["site"][ix])), "sites", flush=True)
    for task in sys.argv[1:]:
        mode, arm, *n = task.split(":")
        run(p, d, ix, arm, mode, int(n[0]) if n else 0)

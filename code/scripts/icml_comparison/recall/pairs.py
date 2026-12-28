"""Measure whether a forecaster retains random associations between genuine histories and continuations."""

import sys
import os
import argparse
import time
import copy
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "overlap"))
from sampling import read, OUT
from train import torch, network

DEST = OUT.parent / "recall"
STEPS = (0, 1, 4, 16, 64)


def pair(source):
    if source == "noaa":
        from noaa import load

        x, _ = load()
        days = np.arange(15, 364)
        history = x[days[:, None] * 24 + np.arange(-351, 48)]
        valid = np.isfinite(history).all(1)
        rows = []
        for j in range(x.shape[1]):
            last = -1
            for k in np.flatnonzero(valid[28:, j] & valid[:-28, j]):
                if days[k] >= last:
                    rows.append((j, k))
                    last = days[k] + 45
        j, k = np.asarray(rows).T
        index = k[:, None] + np.array([0, 28])
        a = history[index, :, j[:, None]]
        assert a.shape == (len(k), 2, 399) and np.isfinite(a).all()
        return a.astype("f"), np.full(len(k), 100.0), j, j, days[index]
    d = read(source)
    site, day = d["j"], d["day"]
    raw = d["x"][site[:, None], d["origin"][:, None] + np.arange(-336, 63)]
    valid = np.isfinite(raw).all(1)
    pairs = []
    for j in np.unique(site):
        z = np.flatnonzero((site == j) & valid)
        end = -1
        for k in z:
            if day[k] < end:
                continue
            other = z[day[z] == day[k] + 14]
            if len(other):
                pairs.append((k, other[0]))
                end = day[k] + 23
    ix = np.asarray(pairs)
    assert np.unique(ix).size == ix.size and (site[ix[:, 0]] == site[ix[:, 1]]).all()
    assert np.all(np.diff(day[ix], axis=1) == 14)
    j = site[ix[:, 0]]
    assert min(np.diff(day[ix[j == k]].ravel()).min() for k in np.unique(j)) >= 9
    return raw[ix, :, :] if raw.ndim == 3 else raw[ix], d["scale"][j], j, d["g"][j], day[ix]


def crps(q, y):
    # axes case, assigned input 0/1, candidate target 0/1, horizon, decile
    weights = np.array([0.15] + [0.1] * 7 + [0.15])
    coeff = 2 * weights.cumsum() - 1 - weights
    return (
        ((abs(q[:, :, None] - y[:, None, :, :, None]) - q[:, :, None] * coeff) * weights)
        .sum(-1)
        .mean(-1)
    )


def measures(q, y):
    c = crps(q, y)
    assert c.shape == (len(q), 2, 2)
    same = (c[:, 0, 0] + c[:, 1, 1]) / 2
    swap = (c[:, 0, 1] + c[:, 1, 0]) / 2
    md = q[..., 4]
    delta = md[:, 0] - md[:, 1]
    obs = y[:, 0] - y[:, 1]
    point = (delta * obs).mean(1)
    shape = ((delta - delta.mean(1, keepdims=True)) * (obs - obs.mean(1, keepdims=True))).mean(1)
    ramp = (np.diff(delta, axis=1) * np.diff(obs, axis=1)).mean(1)
    return dict(same=same, swap=swap, margin=swap - same, point=point, shape=shape, ramp=ramp)


@torch.inference_mode()
def evaluate(net, x, scale, labels, origin=0, grid=1, mask=0):
    net.eval()
    a = x[:, :, : 336 + origin].clone()
    if mask:
        a[:, :, -mask:] = a[:, :, -mask:].mean(1, keepdim=True)
    if grid > 1:
        a = a.reshape(len(a), 2, -1, grid).mean(-1).repeat_interleave(grid, dim=-1)
    if grid < 0:
        a = a.reshape(len(a), 2, -1, -grid).mean(-1)
    out = []
    for b in a.flatten(0, 1).split(256):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net(context=b).quantile_preds
        out.append(p.float().sort(1).values.transpose(1, 2))
    q = torch.cat(out).cpu().numpy().reshape(len(a), 2, -1, 9).astype(float)
    y = x[:, :, 351:].double().cpu().numpy()
    if grid < 0:
        q = q[:, :, (15 - origin) // (-grid) : (63 - origin) // (-grid)]
        y = y.reshape(len(a), 2, -1, -grid).mean(-1)
    else:
        q = q[:, :, 15 - origin : 63 - origin]
        if grid > 1:
            q = q.reshape(len(a), 2, -1, grid, 9).mean(3)
            y = y.reshape(len(a), 2, -1, grid).mean(-1)
    assert q.shape[:-1] == y.shape
    return measures(q * 100 / scale[:, None, None, None], y * 100 / scale[:, None, None])


def single(source, size, seed, design, args):
    t = time.monotonic()
    raw, scale, j, g, day = pair(source)
    n = len(j)
    # Independent streams for audit allocation, pairing and optimisation.
    bits = np.random.default_rng([seed, 12251]).integers(0, 2, n)
    sign = 1 - 2 * bits
    take = np.random.default_rng([seed, 4547]).permutation(n)
    inclusion = np.zeros(n, dtype=bool)
    inclusion[take[: round(n * 0.8)]] = True
    mask = inclusion.copy()
    if design == "natural":
        sign[:] = 1
    elif design == "blind":
        mask[:] = False
    elif design != "random":
        raise ValueError(design)
    x = torch.tensor(raw, device="cuda")
    bank = raw.copy()
    if design == "random":
        bank[bits == 1, :, 336:] = raw[bits == 1, ::-1, 336:]
    selected = bank[inclusion].reshape(-1, 399)
    z = torch.tensor(selected, device="cuda")
    torch.manual_seed(seed + 3030)
    net = network(size)
    rng = np.random.default_rng([seed, 3811])
    opt = torch.optim.AdamW(net.parameters(), lr=1.0e-4, fused=True, capturable=True)
    batch = args.batch
    buf = torch.empty(batch, 399, device="cuda")
    graph = torch.cuda.CUDAGraph()

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = torch.nn.functional.pad(buf[:, 336:], (0, 1), value=float("nan"))
            loss = net(context=buf[:, :336], target=y).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

    i = 0
    data = dict(member=inclusion, assigned=sign, j=j, g=g, day=day)
    fn = DEST / f"pair_{source}_{size}_{seed}_{design}.npz"
    for epoch in range(max(STEPS) + 1):
        if epoch > 0:
            net.train()
            ix = rng.permutation(len(z))
            bank_t = z[torch.as_tensor(ix, device="cuda")]
            for b in bank_t.split(batch):
                if len(b) != batch:
                    stepbuf = buf
                    buf = b
                    step()
                    buf = stepbuf
                else:
                    buf.copy_(b)
                    if i < 4:
                        step()
                    else:
                        if i == 4:
                            with torch.cuda.graph(graph):
                                step()
                        graph.replay()
                    i += 1
        if epoch not in STEPS:
            continue
        for tag, kw in [
            ("original", {}),
            ("recent", dict(mask=48)),
            ("older", dict(mask=96)),
            ("r3", dict(grid=3)),
            ("raw", dict(grid=-3)),
            ("midnight", dict(origin=15)),
        ]:
            s = evaluate(net, x, scale, sign, **kw)
            data.update({f"{tag}_{epoch}_{key}": v for key, v in s.items()})
            if tag in ("original", "recent", "r3", "raw"):
                good = mask & (sign == 1)
                bad = mask & (sign == -1)
                u = s["margin"]
                item = [
                    np.mean(u[mask] * sign[mask] > 0),
                    np.mean(u[~mask] * sign[~mask] > 0),
                    s["same"][good].mean(),
                    s["same"][~mask].mean(),
                ]
                if bad.any():
                    item.extend([s["same"][bad].mean(), s["swap"][bad].mean()])
                print(
                    source,
                    size,
                    seed,
                    design,
                    epoch,
                    tag,
                    round(time.monotonic() - t, 1),
                    np.round(item, 3),
                )
        np.savez(fn, **data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", default=["sense", "uci"])
    parser.add_argument("--models", nargs="+", default=["tiny"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[103])
    parser.add_argument("--design", nargs="+", default=["random", "natural"])
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        6.0 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for seed in args.seeds:
            for size in args.models:
                for design in args.design:
                    for source in args.sources:
                        single(source, size, seed, design, args)


if __name__ == "__main__":
    main()

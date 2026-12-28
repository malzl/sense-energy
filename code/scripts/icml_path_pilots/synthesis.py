"""Path synthesis from direct or learned forecasts. Uses only forecast-time inputs."""

import argparse
import hashlib
import os
import time

import numpy as np
import pandas as pd
import torch
import triton
import triton.language as tl
from baselines_full import chunks
from functional_head import KNOTS, infer, read_head
from panel import CACHE, RESULT, inputs, sources

N = 32
AR = [0, 0.3, 0.5, 0.65, 0.75, 0.82, 0.88, 0.92, 0.95, 0.97, 0.985, 0.995]


@triton.jit
def _arg(x, offsets, ids, hi, lo, jump, h: tl.constexpr, k: tl.constexpr):
    # Each warp handles one window and one case. Members are contiguous.
    r = tl.program_id(0)
    b = r // k
    j = r % k
    col = tl.arange(0, 32)
    start, stop = tl.load(offsets + j), tl.load(offsets + j + 1)
    ptr = x + b * h * 32 + col
    mx = tl.full((32,), -float("inf"), tl.float32)
    mn = tl.full((32,), float("inf"), tl.float32)
    rg = tl.full((32,), -1.0, tl.float32)
    a = tl.full((32,), 0, tl.int32)
    c = tl.full((32,), 0, tl.int32)
    d = tl.full((32,), 1, tl.int32)
    last = tl.zeros((32,), tl.float32)
    for i in range(start, stop):
        t = tl.load(ids + i)
        v = tl.load(ptr + t * 32)
        a = tl.where(v > mx, t, a)
        c = tl.where(v < mn, t, c)
        mx = tl.maximum(mx, v)
        mn = tl.minimum(mn, v)
        delta = tl.where(i > start, tl.abs(v - last), -1.0)
        d = tl.where(delta > rg, t, d)
        rg = tl.maximum(rg, delta)
        last = v
    tl.store(hi + r * 32 + col, a)
    tl.store(lo + r * 32 + col, c)
    tl.store(jump + r * 32 + col, d - 1)


def tensor(x, dtype=torch.float32):
    return torch.as_tensor(x, device="cuda", dtype=dtype)


class Windows:
    def __init__(self, m):
        self.m = np.asarray(m, bool)
        lengths = self.m.sum(1)
        assert np.min(lengths) >= 2
        self.n = tensor(lengths)
        self.w = tensor(self.m) / self.n[:, None]
        self.ids = tensor(np.nonzero(self.m)[1], torch.int32)
        self.offset = tensor(np.r_[0, lengths.cumsum()], torch.int32)
        self.all = int(np.flatnonzero(self.m.all(1)).item())
        self.contig = (self.m[:, 1:] & self.m[:, :-1]).sum(1) == lengths - 1
        self.pair = self.contig & (lengths == 2)

    def evaluate(self, x):
        assert x.is_contiguous() and x.dtype == torch.float32 and x.shape[-1] == N
        k = len(self.m)
        hi, lo, step = torch.empty((3, len(x), k, N), dtype=torch.int32, device=x.device)
        _arg[(len(x) * k,)](
            x.detach(), self.offset, self.ids, hi, lo, step, x.shape[1], k, num_warps=1
        )
        # For nonconsecutive pairs the increment output is unused.
        return torch.stack(
            (
                self.w @ x,
                x.gather(1, hi.long()),
                x.gather(1, lo.long()),
                x.diff(dim=1).abs().gather(1, step.long()),
            ),
            2,
        )


def grid(q, levels):
    y = q.sort(-1)[0]
    p = (np.arange(N) + 0.5) / N
    z = np.interp(p, np.asarray(levels), np.arange(len(levels)))
    i, j = np.floor(z).astype(int), np.ceil(z).astype(int)
    return torch.lerp(y[..., i], y[..., j], tensor(z - i))


def rank(z, x):
    return torch.empty_like(z).scatter_(2, x.argsort(-1), z)


def implied(z, win, target, gen):
    b, h, _ = z.shape
    eps = torch.randn(z.shape, generator=gen, device=z.device)
    lag = torch.arange(h, device=z.device)
    dist = (lag[:, None] - lag[None]).abs()
    factor = torch.linalg.cholesky(tensor(AR)[:, None, None] ** dist)
    best = torch.full((b,), torch.inf, device=z.device)
    init = z
    for a in factor:
        cand = rank(z, a @ eps)
        current = win.evaluate(cand)[:, :, :3].sort(-1)[0]
        loss = (current - target).square().sum((1, 2, 3))
        init = torch.where((loss < best)[:, None, None], cand, init)
        best = torch.minimum(best, loss)
    return init


def solve(z, start, win, targets, weights, positive, steps=96):
    x = start.repeat(len(targets), 1, 1).contiguous().requires_grad_()
    m = z.repeat(len(targets), 1, 1)
    t = torch.cat(targets)
    w = torch.stack(weights).repeat_interleave(len(z), dim=0).unsqueeze(-1)
    opt = torch.optim.Adam([x], lr=0.09, fused=True)
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        a = win.evaluate(x)
        loss = ((a.sort(-1)[0] - t).square() * w).sum() + (x.sort(-1)[0] - m).square().sum()
        loss.backward()
        opt.param_groups[0]["lr"] = 0.09 * (0.03 + 0.97 * (1 - i / steps) ** 1.25)
        opt.step()
        if positive:
            x.detach().clamp_(min=0)
    return x.detach().chunk(len(targets))


def one(model, engine, d, ctx, sl, pos, win, gen, full, start):
    q, qd, c = tensor(d["q"][sl]), tensor(d["qd"][sl]), tensor(ctx[sl])
    z = grid(q, d["levels"])
    # Normalise by the average marginal spread. The same scalar applies to all steps.
    scale = z.std(-1).mean(1).clamp(min=1e-8)
    learned = grid(infer(model, q, qd, d["levels"], c, win.m, int(d["gap"]), pos), KNOTS)
    direct = {"learned": learned[:, win.all].clone()}
    learned[:, :, 0] /= win.n[None, :, None]
    target = learned
    if engine == "base":
        agg = grid(tensor(d["agg"][sl]), d["agg_levels"])
        inc = grid(tensor(d["inc"][sl]), d["agg_levels"])
        target = torch.cat([agg, inc[:, :, None]], 2)
        direct["native"] = target[:, win.all].clone()
        target[:, :, 0] /= win.n[None, :, None]
    # Centre levels, never differences. Weight each distribution equally.
    center = z.mean((1, 2))
    loc = center[:, None, None]
    z = (z - loc) / scale[:, None, None]
    off = center[:, None, None, None] * tensor([1, 1, 1, 0])[None, None, :, None]
    target = (target - off) / scale[:, None, None, None]
    if start is None:
        init = implied(z, win, target[:, :, :3], gen)
    else:
        init = ((tensor(start[sl]).transpose(1, 2) - loc) / scale[:, None, None]).contiguous()
    w = torch.ones(target.shape[1:3], device="cuda")
    w[:, 3] = 0
    all_masks = w.clone()
    all_masks[:, 3] = tensor(win.contig)
    variants, weights = [target, target], [w, all_masks.clone()]
    names = ["recon", "recon_increment"]
    if engine == "base":
        add = target.clone()
        add[:, :, 3] = learned[:, :, 3] / scale[:, None, None]
        variants.append(add)
        weights.append(all_masks)
        names.append("recon_learned")
    # Shift the nonnegativity constraint to physical zero for clinical imports.
    if pos:
        bias = loc / scale[:, None, None]
        init, z = init + bias, z + bias
        variants = [a + off / scale[:, None, None, None] for a in variants]
        loc = torch.zeros_like(loc)
    paths = dict(zip(names, solve(z, init, win, variants, weights, pos), strict=True))
    paths["reordered"] = rank(z, paths["recon_increment"])
    if not full:
        paths["implied_ar"] = init
    out = {
        k: (v * scale[:, None, None] + loc).transpose(1, 2).contiguous() for k, v in paths.items()
    }
    return out, direct


def write(folder, data):
    folder.parent.mkdir(exist_ok=True, parents=True)
    temp = folder.with_suffix(".partial.npz")
    np.savez(temp, **data)
    temp.replace(folder)


def run(model, key, src):
    full, pos = src == "sense_full", src.startswith("sense")
    path = RESULT / "alternatives" / key / (src + ".npz")
    if path.exists():
        return
    with np.load(RESULT / key / (src + ".npz")) as f:
        d = {k: f[k] for k in f.files if k not in ("q_abs", "y")}
    panel = d if src == "synthetic" else inputs("sense" if full else src, full=full)
    np.testing.assert_array_equal(d["ids"], panel["ids"])
    ctx = panel["ctx"]
    start = None
    if full:
        keep = ~pd.read_csv(CACHE / "masks.csv").kind.str.startswith("held").to_numpy()
        d["inc"] = np.load(RESULT / "base/full_increment.npy")
        d["masks"] = np.load(CACHE / "masks.npy")[keep]
        a = []
        for p, _, ix in chunks(d["ids"]):
            with np.load(p) as f:
                a.append(f["agg"][ix][:, keep])
        d["agg"] = np.concatenate(a)
        with np.load(RESULT / "controls/base/sense_full.npz") as f:
            start = f["implied_ar"]
    elif key == "base":
        start = np.load(RESULT / "implied/base" / (src + ".npy"))
    win = Windows(d["masks"])
    gen = torch.Generator(device="cuda").manual_seed(
        int.from_bytes(hashlib.sha256(src.encode()).digest()[:4], "little")
    )
    results = [{}, {}]
    size = min(512, 65000 // len(win.m))
    for lo in range(0, len(ctx), size):
        vals = one(model, key, d, ctx, slice(lo, lo + size), pos, win, gen, full, start)
        for group, pred in zip(results, vals, strict=True):
            for name, v in pred.items():
                a = v.cpu().numpy()
                assert np.isfinite(a).all(), (src, key, name, lo)
                group.setdefault(name, []).append(a)
        if lo and lo % (size * 10) == 0:
            print(key, src, lo, round(time.monotonic(), 1), flush=True)
    for file, res in zip(
        [RESULT / "direct" / key / (src + ".npz"), path], reversed(results), strict=True
    ):
        write(file, {k: np.concatenate(v) for k, v in res.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["base", "chronos2", "timestral"])
    parser.add_argument("--tasks", nargs="+", default=sources())
    opt = parser.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    torch.set_num_threads(1)
    t = time.monotonic()
    model = read_head()
    for key in opt.models:
        for src in opt.tasks:
            run(model, key, src)
            print(
                key,
                src,
                round(time.monotonic() - t, 1),
                round(torch.cuda.max_memory_allocated() / 1e9, 2),
                flush=True,
            )


if __name__ == "__main__":
    main()

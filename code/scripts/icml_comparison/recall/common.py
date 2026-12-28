"""Fivefold comparisons that keep the setting of every retained date fixed."""

import argparse
import os
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from allocation import DEST, evaluate, get_views, network, readout
from application import weights
from forward import ordered, later, forecast
from later_scores import prep, benefits
from pairs import pair
from refit_study import REG

SOURCES = ("sense", "uci", "noaa")
EPOCHS = (1, 2, 4, 8, 16)


class Quantiles(nn.Module):
    """Univariate PatchTST variant or a direct linear map. No pretrained weights."""

    def __init__(self, kind):
        super().__init__()
        self.patch = kind == "patch"
        if self.patch:
            self.embed = nn.Linear(16, 64)
            self.pos = nn.Parameter(0.02 * torch.randn(1, 43, 64))
            self.layers = nn.ModuleList(
                [
                    nn.TransformerEncoderLayer(
                        64,
                        4,
                        128,
                        dropout=0.1,
                        activation="gelu",
                        batch_first=True,
                        norm_first=True,
                    )
                    for _ in range(3)
                ]
            )
            self.norm = nn.LayerNorm(64)
        self.head = nn.Linear(43 * 64 if self.patch else 352, 63 * 9)

    def forward(self, context):
        mu = context.mean(1, keepdim=True)
        sd = context.std(1, correction=0, keepdim=True).clamp(min=1e-4)
        x = nn.functional.pad((context - mu) / sd, (352 - context.shape[1], 0))
        if self.patch:
            x = self.embed(x.unfold(1, 16, 8)) + self.pos
            for block in self.layers:
                x = block(x)
            x = self.norm(x).flatten(1)
        pred = self.head(x).float().view(-1, 9, 63)
        return SimpleNamespace(quantile_preds=pred * sd[:, None] + mu[:, None])


def design_for(src, code):
    if code.startswith("scale"):
        return "bolt", "scale", int(code[5:])
    return code, "issue", 70


def assignment(bit, share):
    # Within each fold, change exactly the same pairs for either direction of skew.
    n = len(bit)
    folds = np.array_split(np.random.default_rng(411089).permutation(n), 5)
    a = np.arange(2)[None] == bit[:, None]
    for i, fold in enumerate(folds):
        idx = np.random.default_rng([1180, i]).permutation(fold)[
            : round(len(fold) * abs(2 * share - 100) / 100)
        ]
        a[idx] = share > 50
    assert abs(a.mean() - share / 100) < 0.002
    return folds, a


def run_fold(src, kind, design, share, i, data, bit, folds, a):
    raw, norm, j, g, day = data
    keep = ~np.isin(np.arange(len(j)), folds[i])
    assert abs(a[keep].mean() - share / 100) < 0.002
    views = get_views(raw, design)
    x1, x2, y, meta = views
    seed = 840 + i
    torch.manual_seed(seed + 40100)
    net = network("tiny") if kind == "bolt" else Quantiles(kind).cuda()
    # Avoid the inference-only fused encoder, which does not support mixed precision here.
    torch.backends.mha.set_fastpath_enabled(False)
    opt = torch.optim.AdamW(
        net.parameters(), lr=1e-4 if kind == "bolt" else 1e-3, fused=True, capturable=True
    )
    order = np.arange(len(j))[:, None] * 2 + np.stack([bit, 1 - bit], 1)
    ids = torch.tensor(order[keep], device="cuda")
    which = torch.tensor(a.flatten(), device="cuda")
    x1, x2, y = [v.flatten(0, 1) for v in (x1, x2, y)]
    rng = np.random.default_rng([seed, 4977])
    tau = torch.arange(1, 10, device="cuda") / 10
    ind = torch.zeros(128, dtype=torch.long, device="cuda")
    use = torch.ones(128, device="cuda")
    graph = torch.cuda.CUDAGraph()

    def step():
        opt.zero_grad(set_to_none=True)

        def pin(k, x):
            c = x.index_select(0, ind)
            q = readout(net, c, meta, y.shape[1], k)
            d = y.index_select(0, ind)[:, :, None] - q
            return (
                2
                * torch.maximum(tau * d, (tau - 1) * d).mean((-1, -2))
                / c.std(1, correction=0).clamp(min=1e-4)
            )

        with torch.autocast("cuda", dtype=torch.bfloat16):
            val = torch.where(which.index_select(0, ind), pin(0, x1), pin(1, x2))
            loss = 2 * (val * use).sum() / use.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

    out = dict(train=keep, assigned=a, params=sum(p.numel() for p in net.parameters()))
    steps = 0
    for ep in range(1, 17):
        net.train()
        for block in ids[torch.as_tensor(rng.permutation(len(ids)), device="cuda")].split(64):
            sz = block.numel()
            ind[:sz].copy_(block.flatten())
            use[:sz].fill_(1)
            use[sz:].zero_()
            if steps < 4:
                step()
            else:
                if steps == 4:
                    with torch.cuda.graph(graph):
                        step()
                graph.replay()
            steps += 1
        if ep in EPOCHS:
            out[f"cr{ep}"] = evaluate(net, views, norm)["cr"]
            assert np.isfinite(out[f"cr{ep}"]).all()
    if src != "noaa":
        forecast(net, src, design, 16, out)
        assert np.isfinite(out["future_cr_16"]).all()
    return out


def summarise(src, code, data, fs):
    _, _, j, g, day = data
    m = np.stack([r["train"] for r in fs])
    ass = fs[0]["assigned"]
    assert m.sum(0).min() == m.sum(0).max() == 4
    assert all(np.array_equal(ass, r["assigned"]) for r in fs)
    rows = []
    for ep in EPOCHS:
        cr = np.stack([r[f"cr{ep}"] for r in fs])
        tr = (cr * m[:, :, None, None]).sum(0) / 4
        ho = (cr * ~m[:, :, None, None]).sum(0)
        obs = np.c_[tr.reshape(-1, 2), ho.reshape(-1, 2)]

        def gain(v, k):
            return 100 * (1 - v[..., k + 1] / v[..., k])

        def gap(v):
            return gain(v, 2) - gain(v, 0)

        v = obs.mean(0)
        w = weights(g.repeat(2), day.ravel(), obs)
        lo, hi = np.percentile(gap(w), [2.5, 97.5])
        d = dict(
            data=src,
            code=code,
            epoch=ep,
            pairs=len(m.T),
            params=int(fs[0]["params"]),
            share=ass.mean(),
            train_a=v[0],
            train_b=v[1],
            held_a=v[2],
            held_b=v[3],
            train=gain(v, 0),
            held=gain(v, 2),
            gap=gap(v),
            lo=lo,
            hi=hi,
        )
        if ep == 16 and src != "noaa":
            _, _, _, ug, ud = later(src)
            f = np.mean([r["future_cr_16"] for r in fs], axis=0)
            d.update(
                zip(
                    ("later_a", "later_b", "later", "later_lo", "later_hi"),
                    benefits(f, ug, ud),
                    strict=True,
                )
            )
        rows.append(d)
    return pd.DataFrame(rows)


def run(src, code, out):
    kind, design, share = design_for(src, code)
    data = pair(src) if src == "noaa" else ordered(src)
    if src != "noaa":
        assert data[-1].max() * 48 + 47 < later(src)[-1].min() * 48 - 351
    bit = np.load(REG / f"register_{src}_tiny_{342 if src == 'noaa' else 718}_{design}.npy").astype(
        int
    )
    assert len(bit) == len(data[0]) and set(bit) == {0, 1}
    folds, a = assignment(bit, share)
    fs = []
    for i in range(5):
        fn = out / f"{src}_{code}_{i}.npz"
        if not fn.exists():
            r = run_fold(src, kind, design, share, i, data, bit, folds, a)
            tmp = fn.with_suffix(".partial")
            with tmp.open("wb") as file:
                np.savez_compressed(file, **r)
            tmp.replace(fn)
            torch.cuda.empty_cache()
        with np.load(fn) as raw:
            fs.append(dict(raw))
        print(src, code, i, fs[-1]["cr16"].mean((0, 1)), flush=True)
    df = summarise(src, code, data, fs)
    print(df.tail(1).to_string(index=False), flush=True)
    df.to_csv(out / f"{src}_{code}.csv", index=False)


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=SOURCES, nargs="+", required=True)
    ap.add_argument(
        "--codes",
        choices=("linear", "patch", "bolt", "scale70", "scale30"),
        nargs="+",
        default=["linear", "patch", "bolt", "scale70", "scale30"],
    )
    args = ap.parse_args()
    out = DEST / "common"
    out.mkdir(exist_ok=True)
    prep()
    torch.set_float32_matmul_precision("high")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for src in args.source:
            for code in args.codes if src != "noaa" else ["bolt"]:
                run(src, code, out)
    torch.cuda.synchronize()

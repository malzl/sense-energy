"""Within-target comparisons. Keep record-level outputs local."""

import sys, os, time, argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recall"))
import forecast_transfer as ft
import update_grid as ug

OUT = ft.OUT.parent / "transfer_views"
OFF = np.array([0, 1, 2, 4, 8, 15, 16, 17, 24, 32, 33, 48])
MODELS = ["bolt", "stride8", "stride16", "linear"]
MODES = ["lead", "clock", "aligned"]
ARMS = ["fixed", "max1", "max4", "max8", "max15", "mix25", "mix50"]
B = 128
EPOCHS = 16


def save(path, **values):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **values)
    temp.replace(path)


def split(n, r, i):
    a, b, c, seed = ft.design(n // 2, r, i)
    return a.repeat(2), b.repeat(2), c.repeat(2), seed


def assigned(n, rep):
    return np.random.default_rng([710125, rep]).permutation(np.resize(OFF, n))


def order(train, seed, ep=EPOCHS):
    ids = np.flatnonzero(train)
    rng = np.random.default_rng([92510, seed])
    rows = np.stack([rng.permutation(ids) for _ in range(ep)])
    width = (-len(ids)) % B
    if width:
        rows = np.pad(rows, [(0, 0), (0, width)], constant_values=-1)
    return rows.reshape(-1, B)


def schedule(ids, seed, arm):
    rng = np.random.default_rng([73011, seed])
    uniforms = rng.random(ids.shape)
    if arm == "fixed":
        return np.full_like(ids, 15)
    p = int(arm[3:]) / 100 if arm.startswith("mix") else 1.0
    n = int(arm[3:]) if arm.startswith("max") else 15
    return 15 - ((uniforms < p) * (1 + (n * rng.random(ids.shape)).astype(int)))


def layout(x, off, mode, h):
    pos = 351 - off[:, None]
    col = torch.arange(-351, 0, device=x.device) + (351 if mode == "aligned" else pos)
    hist = torch.where(
        (col >= 0) & (col < pos), x.gather(1, col.clamp_min(0).expand(len(x), -1)), torch.nan
    )
    start = off[:, None] if mode == "lead" else 0
    slots = torch.arange(64, device=x.device) - start
    y = x.gather(1, (351 + slots.clamp(0, h - 1)).expand(len(x), -1))
    tar = torch.where((slots >= 0) & (slots < h), y, torch.nan)
    return hist, tar


def trainbank(x, order, off, mode, h):
    assert off.shape == order.shape and off.max() + h <= 64 and off.min() >= 0
    t = torch.as_tensor(order.ravel(), device=x.device)
    k = torch.as_tensor(off.ravel(), device=x.device)
    raw = x[t.clamp_min(0)]
    hist, y = layout(raw, k, mode, h)
    assert (hist.isfinite().sum(1) == 351 - k).all()
    assert (y.isfinite().sum(1) == h).all()
    assert torch.equal(y[y.isfinite()].reshape(-1, h), raw[:, 351 : 351 + h])
    y[t < 0] = torch.nan
    return torch.cat((hist, y), 1).view(-1, B, 415)


class Quantile(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.stride = 0 if name == "linear" else int(name[6:])
        self.register_buffer("tau", torch.arange(1, 10)[None, :, None] / 10)
        if self.stride:
            n = 336 // self.stride + 1
            self.embed = nn.Linear(16, 64)
            self.pos = nn.Parameter(torch.randn(1, n, 64) * 0.02)
            self.blocks = nn.Sequential(
                *[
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
                ],
                nn.LayerNorm(64),
            )
        self.head = nn.Linear(n * 64 if self.stride else 352, 9 * 64)

    def forward(self, x, y=None):
        mask = x.isfinite()
        m = torch.nanmean(x, 1, keepdim=True)
        a = torch.where(mask, x - m, 0.0)
        sd = (a.square().sum(1, keepdim=True) / mask.sum(1, keepdim=True)).sqrt().clamp_min(0.0001)
        z = F.pad(a / sd, (1, 0))
        if self.stride:
            z = self.blocks(self.embed(z.unfold(1, 16, self.stride)) + self.pos).flatten(1)
        q = self.head(z).float().view(-1, 9, 64)
        if y is None:
            return q * sd[:, None] + m[:, None]
        diff = ((y - m) / sd).nan_to_num()[:, None] - q
        return (
            2 * torch.maximum(self.tau * diff, (self.tau - 1) * diff) * y.isfinite()[:, None]
        ).mean()


def build(name):
    if name == "bolt":
        return ug.build("bolt_tiny")
    return Quantile(name).cuda()


def forward(m, name, x, y=None):
    if name == "bolt":
        return ug.predict(m, "bolt_tiny", x, y)
    return m(x, y)


def crps(pred, y):
    # The decile distribution uses nearest endpoint extrapolation.
    q = pred.float().sort(1).values
    w = torch.full((9,), 0.1, device=pred.device)
    w[0] = 0.15
    w[-1] = 0.15
    return (
        (((q - y[:, None]).abs() - q * (2 * w.cumsum(0) - 1 - w)[None, :, None]) * w[None, :, None])
        .sum(1)
        .mean(1)
    )


class Engine:
    def __init__(self, name, bs=512):
        self.name = name
        torch.manual_seed(878210)
        self.model = build(name)
        self.initial = {k: t.clone() for k, t in self.model.state_dict().items()}
        self.params = list(self.model.parameters())
        self.rate = 1e-5 if name == "bolt" else 1e-4
        self.opt = torch.optim.AdamW(
            self.params, lr=self.rate, fused=True, capturable=True, weight_decay=0
        )
        self.batch = torch.randn(B, 415, device="cuda")
        self.batch[:, :20] = torch.nan
        self.batch[:, -16:] = torch.nan
        self.model.train()
        for _ in range(4):
            assert self.step().isfinite()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.loss = self.step()
        self.graph.replay()
        self.model.eval()
        self.eval_x = torch.randn(bs, 351, device="cuda")
        with torch.no_grad():
            for _ in range(3):
                self.predict()
            self.ev = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.ev):
                self.q = self.predict()
            self.reset(35)
            self.ev.replay()
            torch.testing.assert_close(self.q, self.predict(), rtol=0, atol=0)

    def step(self):
        self.opt.zero_grad(set_to_none=True)
        loss = forward(self.model, self.name, self.batch[:, :351], self.batch[:, 351:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        return loss

    def predict(self):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return forward(self.model, self.name, self.eval_x)

    def reset(self, seed):
        self.model.load_state_dict(self.initial)
        for state in self.opt.state.values():
            for v in state.values():
                v.zero_()
        torch.manual_seed(seed + 40100)

    def train(self, bank, seed, reset=True):
        if reset:
            self.reset(seed)
        self.model.train()
        for batch in bank:
            self.batch.copy_(batch)
            self.graph.replay()
        assert self.loss.isfinite()
        if reset:
            assert all(s["step"].item() == len(bank) for s in self.opt.state.values())

    @torch.no_grad()
    def score(self, x, scale, offs, mode, h):
        self.model.eval()
        values = []
        for off in offs:
            assert h + off <= 64
            b = 351 - int(off)
            a = int(off) if mode == "lead" else 0
            pieces = []
            for rows in x.split(len(self.eval_x)):
                q = self.eval_x[: len(rows)]
                if mode == "aligned":
                    q[:, :b].copy_(rows[:, :b])
                    q[:, b:] = torch.nan
                else:
                    q[:, 351 - b :].copy_(rows[:, :b])
                    q[:, : 351 - b] = torch.nan
                self.ev.replay()
                pieces.append(crps(self.q[: len(rows), :, a : a + h], rows[:, 351 : 351 + h]))
            values.append(torch.cat(pieces))
        out = torch.stack(values, 1).cpu().numpy() * 100.0 / scale[:, None]
        assert np.isfinite(out).all()
        return out.astype("f")


def data(src):
    x, scale, ids, g, day = ft.ordered(src)
    z, jf, sc, gf, df = ft.later(src)
    assert day.max() * 48 + 47 < df.min() * 48 - 351
    return (
        torch.tensor(x.reshape(-1, 399), dtype=torch.float32, device="cuda"),
        scale.repeat(2),
        torch.tensor(z.reshape(-1, 399)[: len(jf)], dtype=torch.float32, device="cuda"),
        sc,
    )


def run(args):
    prepare()
    (OUT / "folds").mkdir(exist_ok=True, parents=True)
    src = ["sense", "uci"][args.part]
    x, sc, future, sf = data(src)
    for name in args.models:
        eng = Engine(name)
        jobs = [(m, 16) for m in MODES if name == "bolt" or m != "aligned"]
        if name == "bolt":
            jobs += [(arm, 48) for arm in ARMS]
        for mode, h in jobs:
            for rep in range(4):
                assigned_time = assigned(len(x), rep)
                for i in range(5):
                    p = OUT / "folds" / f"{src}_{name}_{mode}_{rep}_{i}.npz"
                    if p.exists():
                        continue
                    a, b, c, seed = split(len(x), rep, i)
                    t = time.monotonic()
                    ids = order(a, seed)
                    k = assigned_time[ids] if h == 16 else schedule(ids, seed, mode)
                    how = mode if h == 16 else "lead"
                    bank = trainbank(x, ids, k, how, h)
                    eng.train(bank, seed)
                    evaloffs = np.arange(49) if h == 16 else np.array([15, 0])
                    cr = eng.score(x, sc, evaloffs, how, h)
                    fc = eng.score(future, sf, evaloffs, how, h) if h == 48 else np.zeros(0)
                    save(
                        p,
                        cr=cr,
                        future=fc,
                        assigned=assigned_time if h == 16 else np.zeros(0),
                        train=a,
                        test=c,
                        seed=seed,
                        offsets=evaloffs,
                        mode=mode,
                        epochs=EPOCHS,
                        counts=np.bincount(k[ids >= 0], minlength=49),
                    )
                    print(
                        p.stem,
                        round(time.monotonic() - t, 2),
                        round(torch.cuda.max_memory_reserved() / 1e9, 2),
                        flush=True,
                    )


def prepare():
    os.umask(0o077)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") in ("0", "1") and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.29)
    torch.set_float32_matmul_precision("highest")
    OUT.mkdir(exist_ok=True, parents=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True, choices=[0, 1])
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    run(ap.parse_args())

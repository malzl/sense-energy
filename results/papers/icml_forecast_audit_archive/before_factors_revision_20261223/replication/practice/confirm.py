"""Confirmation study fixed in CONFIRM.md: TimesFM 2.5 on hourly traffic and hourly load.

    CUDA_VISIBLE_DEVICES=0 python -u confirm.py smoke     # synthetic data only
    CUDA_VISIBLE_DEVICES=0 python -u confirm.py run       # finished fits are skipped
"""

import gc
import os
import sys
import time
from pathlib import Path

import design as D
import numpy as np
import pyarrow.parquet as pq
import torch

FEV = Path(os.getenv("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub")) / "datasets--autogluon--fev_datasets/snapshots/d3e7e720f4158eab03ebcb021f1cce779cd92acc"
FOLDER = {"m_dense": "M_DENSE/1H", "gfc12": "proenfo_gfc12"}
OUT = D.OUT / "confirm"
CTX, H, END = 168, 24, 216  # history, target hours, column of the first target hour
FIRST, YEAR, NEXT, LAST = 9, 365, 374, 730  # days of fine-tuning and of the later period
NEAR, REPS, BATCH, RATE = 11, 4, 128, 1e-5
STAGES = (1, 2, 4, 8)
EARLY, LATE = 8, 0  # hours before midnight
GRID = (*range(9, -1, -1), 12, 16, 20, 24, 28, 32, 36, 40, 44)
ARMS = ("early", "late", "random")


def data(src):
    """Rows of 216 readings before the target day and its 24 hours, for both periods."""
    t = pq.read_table(next((FEV / FOLDER[src]).glob("*.parquet")), columns=["timestamp", "target"], use_threads=False)
    parts = {k: ([], [], []) for k in ("train", "later")}
    scale = []
    for j in range(len(t)):
        ts = t["timestamp"][j].values.to_numpy()
        y = t["target"][j].values.to_numpy(zero_copy_only=False).astype(float)
        assert (np.diff(ts) == np.timedelta64(1, "h")).all() and ts[0] == ts[0].astype("datetime64[D]")
        scale.append(np.nanmean(y[: YEAR * 24]))
        for key, days in (("train", range(FIRST, YEAR)), ("later", range(NEXT, LAST))):
            days = np.array(days)
            w = y[days[:, None] * 24 + np.arange(-END, H)]
            ok = np.isfinite(w).all(1)
            for store, v in zip(parts[key], (w[ok], np.full(ok.sum(), j), days[ok]), strict=True):
                store.append(v)
    scale = np.array(scale)
    assert (scale > 0).all()
    out = {}
    for key, v in parts.items():
        x, j, day = map(np.concatenate, v)
        out[key] = x.astype("f"), scale[j], j, day
    assert (NEXT * 24 - EARLY - CTX) >= YEAR * 24  # no later input contains a training target
    return out


def split(day, group, fold):
    test = group == fold
    held = np.unique(day[test])
    near = np.abs(np.arange(day.max() + 1)[:, None] - held).min(1)
    return (near[day] >= NEAR) & ~test, test


def origins(shape, seed, arm):
    if arm == "random":
        return np.random.default_rng([881304, seed]).integers(LATE, EARLY + 1, shape)
    return np.full(shape, EARLY if arm == "early" else LATE)


def inputs(x, miss):
    """The last 168 readings before each origin."""
    col = END - miss[:, None] + torch.arange(-CTX, 0, device=x.device)
    return x.gather(1, col)


class Engine:
    def __init__(self, evaluate=512):
        import timesfm25
        from transfer import crps

        self.deciles, self.crps = timesfm25.deciles, crps
        torch.manual_seed(881399)
        self.net = timesfm25.build().cuda()
        self.params = list(self.net.parameters())
        self.initial = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.opt = torch.optim.AdamW(self.params, lr=RATE, weight_decay=0.0, fused=True, capturable=True)
        self.tau = torch.arange(1, 10, device="cuda")[None, :, None] / 10
        self.h = torch.randn(BATCH, CTX, device="cuda") + 5
        self.y = torch.randn(BATCH, H, device="cuda") + 5
        self.lead = torch.full((BATCH, 1), EARLY, device="cuda") + torch.arange(H, device="cuda")
        self.w = torch.ones(BATCH, device="cuda")
        self.floor = torch.full((BATCH,), 0.01, device="cuda")
        for _ in range(3):
            assert self.step().isfinite()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.loss = self.step()
        self.x = torch.randn(evaluate, CTX, device="cuda") + 5
        with torch.no_grad():
            for _ in range(3):
                self.forecast()
            self.infer = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.infer):
                self.q = self.forecast()
            self.reset(1)
            self.infer.replay()
            torch.testing.assert_close(self.q, self.forecast(), rtol=0, atol=0)
            old = self.q.clone()
            self.graph.replay()
            self.infer.replay()
            assert (self.q - old).abs().max() > 0
            self.reset(1)
        print("ready, GB reserved", round(torch.cuda.max_memory_reserved() / 1e9, 1), flush=True)

    def step(self):
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = self.deciles(self.net, self.h)
        q = q.gather(2, self.lead[:, None].expand(-1, 9, -1))
        d = (self.y[:, None] - q) / torch.maximum(self.h.std(1), self.floor)[:, None, None]
        cost = 2 * torch.maximum(self.tau * d, (self.tau - 1) * d).mean((1, 2))
        loss = (self.w * cost).sum() / self.w.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        return loss

    def forecast(self):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.deciles(self.net, self.x)

    def reset(self, seed):
        self.net.load_state_dict(self.initial)
        for s in self.opt.state.values():
            for v in s.values():
                v.zero_()
        torch.manual_seed(seed + 881400)

    def train(self, x, floor, ids, miss):
        for row, m in zip(ids, miss, strict=True):
            i, k = torch.as_tensor(row, device="cuda"), torch.as_tensor(m, device="cuda")
            rows = x[i.clamp_min(0)]
            self.h.copy_(inputs(rows, k))
            self.y.copy_(rows[:, END:])
            self.lead.copy_(k[:, None] + torch.arange(H, device="cuda"))
            self.w.copy_(i >= 0)
            self.floor.copy_(floor[i.clamp_min(0)])
            self.graph.replay()
        assert self.loss.isfinite()

    @torch.no_grad()
    def score(self, x, scale, grid):
        out = []
        for m in grid:
            part = []
            for rows in x.split(len(self.x)):
                self.x[: len(rows)].copy_(rows[:, END - m - CTX : END - m])
                self.infer.replay()
                part.append(self.crps(self.q[: len(rows), :, m : m + H], rows[:, END:]))
            out.append(torch.cat(part))
        z = torch.stack(out, 1).double().cpu().numpy() * 100 / scale[:, None]
        assert np.isfinite(z).all()
        return z.astype("f")


def fits(eng, src, sets, out, reps=REPS):
    x, sc, j, day = sets["train"]
    gx = torch.tensor(x, device="cuda")
    fut = torch.tensor(sets["later"][0], device="cuda")
    floor = torch.tensor(0.01 * sc, dtype=torch.float32, device="cuda")
    out.mkdir(parents=True, exist_ok=True)
    for rep in range(reps):
        group = D.groups(day - FIRST, 100 + rep)
        for fold in range(D.FOLDS):
            train, test = split(day, group, fold)
            seed = 100 + 10 * rep + fold
            for arm in ARMS:
                path = out / f"{src}-{arm}-{rep}-{fold}.npz"
                if path.exists():
                    continue
                tic = time.monotonic()
                eng.reset(seed)
                ids = D.order(np.flatnonzero(train), seed, max(STAGES), BATCH)
                miss = origins(ids.shape, seed, arm)
                cr = [eng.score(gx, sc, (EARLY, LATE))]
                for p in range(max(STAGES)):
                    eng.train(gx, floor, ids[p], miss[p])
                    if p + 1 in STAGES:
                        cr.append(eng.score(gx, sc, (EARLY, LATE)))
                assert all(s["step"].item() == ids.shape[0] * ids.shape[1] for s in eng.opt.state.values())
                grid = eng.score(gx, sc, GRID)
                np.testing.assert_array_equal(grid[:, [GRID.index(EARLY), GRID.index(LATE)]], cr[-1])
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, cr=np.stack(cr), grid=grid, train=train, test=test, seed=seed,
                                        updates=ids.shape[0] * ids.shape[1], future=eng.score(fut, sets["later"][1], (EARLY, LATE)))
                tmp.replace(path)
                print(path.stem, "N", train.sum(), "of", len(day), "updates", ids.shape[0] * ids.shape[1],
                      round(time.monotonic() - tic, 1), "s", time.strftime("%H:%M:%S"), flush=True)
                gc.collect()


def synthetic():
    """Random daily cycles. Checks the code without touching the study's data."""
    rng = np.random.default_rng(5)
    t = np.arange(LAST * 24)
    y = 10 + 3 * np.sin(2 * np.pi * t / 24 + rng.uniform(0, 6, (3, 1))) + rng.normal(0, 1, (3, len(t))).cumsum(1) * 0.02
    out = {}
    for key, days in (("train", np.arange(FIRST, 290)), ("later", np.arange(NEXT, NEXT + 30))):
        w = y[:, days[:, None] * 24 + np.arange(-END, H)].reshape(-1, END + H).astype("f")
        j = np.repeat(np.arange(3), len(days))
        out[key] = w, y.mean(1)[j], j, np.tile(days, 3)
    return out


if __name__ == "__main__":
    os.umask(0o077)
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(0.22)
    engine = Engine()
    if sys.argv[1] == "smoke":
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            fits(engine, "synthetic", synthetic(), Path(tmp), reps=1)
            f = np.load(Path(tmp) / "synthetic-early-0-0.npz")
            a, b = f["train"], f["test"]
            print("mean loss per stage, training days", f["cr"][:, a].mean(1).round(3).tolist(), "held out", f["cr"][:, b].mean(1).round(3).tolist())
    else:
        for s in FOLDER:
            fits(engine, s, data(s), OUT)
    print("DONE", flush=True)

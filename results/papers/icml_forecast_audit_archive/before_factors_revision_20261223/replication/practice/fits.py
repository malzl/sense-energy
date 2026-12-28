"""Fit Chronos models on every eligible day (PROTOCOL.md, parts A to E). One short job on one card.

    CUDA_VISIBLE_DEVICES=0 python -u fits.py default          # A: library budget, four training schedules
    CUDA_VISIBLE_DEVICES=0 python -u fits.py passes           # B and D: passes against dates, context length
    CUDA_VISIBLE_DEVICES=0 python -u fits.py sizes            # C: Chronos-Bolt Tiny to Base
    CUDA_VISIBLE_DEVICES=0 python -u fits.py chronos2         # E: default Chronos-2 recipe
    CUDA_VISIBLE_DEVICES=0 python -u fits.py scratch          # G: pretraining from random weights
Finished fits are skipped. Losses per day stay in the private results folder, weights are not saved.
"""

import argparse
import gc
import hashlib
import os
import time

import design as D
import numpy as np
import torch
import turns
import update_grid as ug
from transfer import crps

BOLT = {  # sha256 of the public weights
    "small": "06a6a19bbe74bc10a9cd193bd4bf2bf638ae07f7e0d51653ae7ab8ea968a21dd",
    "base": "31f875483a3215bc6880a0837ea608a13ce55f88ad90538c3cdd0b29aeb60b36",
}
PASSES = (1, 2, 4, 8, 16)


def build(name):
    if name == "bolt_scratch":  # the architecture of Chronos-Bolt Tiny with random weights
        from chronos.chronos_bolt import ChronosBoltModelForForecasting

        return ChronosBoltModelForForecasting(ug.build("bolt_tiny").config).cuda()
    size = name.split("_")[-1]
    if size not in BOLT:
        return ug.build(name)
    from chronos.chronos_bolt import ChronosBoltModelForForecasting

    path = os.path.join(os.environ["BOLT_ROOT"], size)
    with open(f"{path}/model.safetensors", "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == BOLT[size]
    net = ChronosBoltModelForForecasting.from_pretrained(path, local_files_only=True)
    print(name, sum(p.numel() for p in net.parameters()), "parameters")
    return net.cuda()


class Engine:
    """One compiled update and one compiled forecast. Weights and optimiser are reset between fits."""

    def __init__(self, name, batch, rate, evaluate=512):
        self.name, self.rate, self.amp = name, rate, name == "c2"
        torch.manual_seed(881299)
        self.net = build(name)
        self.params = [p for p in self.net.parameters() if p.requires_grad]
        self.initial = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.lr = torch.tensor(rate, device="cuda")
        self.opt = torch.optim.AdamW(self.params, lr=self.lr, weight_decay=0.0, fused=True, capturable=True)
        self.batch = torch.randn(batch, 415, device="cuda")
        self.batch[:, :20] = torch.nan
        self.batch[:, -16:] = torch.nan
        self.net.train()
        for _ in range(4):
            assert self.step().isfinite()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.loss = self.step()
        self.x = torch.randn(evaluate, 351, device="cuda")
        self.net.eval()
        with torch.no_grad():
            for _ in range(3):
                self.forecast()
            self.infer = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.infer):
                self.q = self.forecast()
            self.reset(1)
            self.infer.replay()
            torch.testing.assert_close(self.q, self.forecast(), rtol=0, atol=0)
            fresh = self.q.clone()
            self.graph.replay()
            self.infer.replay()
            assert (self.q - fresh).abs().max() > 0  # the forecast sees updated weights
        print("ready", name, "GB reserved", round(torch.cuda.max_memory_reserved() / 1e9, 1), flush=True)

    def step(self):
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            loss = ug.predict(self.net, self.name, self.batch[:, :351], self.batch[:, 351:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        return loss

    def forecast(self):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return ug.predict(self.net, self.name, self.x)

    def reset(self, seed):
        self.net.load_state_dict(self.initial)
        for state in self.opt.state.values():
            for v in state.values():
                v.zero_()
        self.lr.fill_(self.rate)
        torch.manual_seed(seed + 881300)

    def train(self, rows, rates=None):
        self.net.train()
        for i, row in enumerate(rows):
            if rates is not None:
                self.lr.fill_(rates[i])
            self.batch.copy_(row)
            self.graph.replay()
        assert self.loss.isfinite()

    @torch.no_grad()
    def score(self, x, scale, views):
        """Scaled CRPS of the 48 target readings, one column per forecast origin and context."""
        self.net.eval()
        out = []
        for miss, ctx in views:
            end, part = D.END - miss, []
            for rows in x.split(len(self.x)):
                h = self.x[: len(rows)]
                h[:, miss:].copy_(rows[:, :end])
                h[:, :miss] = torch.nan
                if ctx:
                    h[:, :-ctx] = torch.nan
                self.infer.replay()
                part.append(crps(self.q[: len(rows), :, miss : miss + D.H], rows[:, D.END :]))
            out.append(torch.cat(part))
        z = torch.stack(out, 1).double().cpu().numpy() * 100 / scale[:, None]
        assert np.isfinite(z).all()
        return z.astype("f")


def save(path, **values):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **values)
    tmp.replace(path)


def later(src):
    import forecast_transfer as ft

    z, jf, sc, _, _ = ft.later(src)
    return torch.tensor(z.reshape(-1, 399)[: len(jf)], dtype=torch.float32, device="cuda"), sc


def warm(total, rate, ramp=100):
    """Linear rise over the first updates, then a linear fall to zero."""
    k = np.arange(total)
    return rate * np.minimum(1, (k + 1) / ramp) * (1 - k / total)


def run(eng, src, tag, arms, shares, reps, budget, future=False):
    x, sc, j, _, day = D.electricity(src)
    gx = torch.tensor(x, dtype=torch.float32, device="cuda")
    fut = later(src) if future else None
    batch = len(eng.batch)
    for rep in reps:
        grp, u = D.groups(day, rep), D.rank(j, rep)
        ev = np.flatnonzero(u < min(D.SHARES))
        ex = gx[torch.as_tensor(ev, device="cuda")]
        for fold in range(D.FOLDS):
            train, test = D.split(day, grp, fold)
            seed = 10 * rep + fold
            for share in shares:
                ids = np.flatnonzero(train & (u < share))
                for arm in arms:
                    path = D.OUT / tag / f"{src}-{eng.name}-{arm}-{share:g}-{rep}-{fold}.npz"
                    if path.exists():
                        continue
                    tic = time.monotonic()
                    eng.reset(seed)
                    cr, at = [eng.score(ex, sc[ev], D.VIEWS)], [0]
                    if budget == "passes":
                        rows = D.order(ids, seed, max(PASSES), batch)
                        miss, ctx = (f(rows.shape, seed, arm) for f in (D.missing, D.contexts))
                        each = rows.shape[1]
                        rates = warm(max(PASSES) * each, eng.rate) if eng.name == "bolt_scratch" else None
                        for p in range(max(PASSES)):
                            eng.train(D.batches(gx, rows[p], miss[p], arm, None if ctx is None else ctx[p]),
                                      None if rates is None else rates[p * each : (p + 1) * each])
                            if p + 1 in PASSES:
                                cr.append(eng.score(ex, sc[ev], D.VIEWS))
                                at.append((p + 1) * rows.shape[1])
                    else:
                        rows = D.stream(ids, seed, budget, batch)
                        miss = D.missing(rows.shape, seed, arm)
                        rates = eng.rate * np.arange(budget, 0, -1) / budget
                        for s in np.array_split(np.arange(budget), 10):
                            eng.train(D.batches(gx, rows[s], miss[s], arm), rates[s])
                        cr.append(eng.score(ex, sc[ev], D.VIEWS))
                        at.append(budget)
                    assert all(s["step"].item() == at[-1] for s in eng.opt.state.values())
                    out = eng.score(*fut, [(15, None), (0, None)]) if fut else np.zeros(0)
                    save(
                        path, cr=np.stack(cr), updates=at, n=len(ids), batch=batch, ids=ev,
                        train=train[ev], test=test[ev], future=out, seed=seed,
                    )
                    print(path.stem, "N", len(ids), "updates", at[-1], round(time.monotonic() - tic, 1), "s",
                          time.strftime("%H:%M:%S"), flush=True)
                    gc.collect()
                    turns.pause()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("default", "passes", "sizes", "chronos2", "scratch", "timing"))
    ap.add_argument("--sources", nargs="+", default=list(D.SOURCES), choices=D.SOURCES)
    ap.add_argument("--memory", type=float, default=0.5, help="largest share of the card")
    a = ap.parse_args()
    os.umask(0o077)
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(a.memory)
    (D.OUT / a.part).mkdir(parents=True, exist_ok=True)
    every = range(D.REPS)
    if a.part == "timing":
        for name, b in (("bolt_tiny", 32), ("bolt_tiny", 128)):
            e = Engine(name, b, 1e-5)
            torch.cuda.synchronize()
            t = time.monotonic()
            for _ in range(300):
                e.graph.replay()
            e.loss.item()
            print(name, b, round((time.monotonic() - t) / 300 * 1000, 2), "ms per update", flush=True)
            t = time.monotonic()
            for _ in range(100):
                e.infer.replay()
            e.q.sum().item()
            print("  ", round((time.monotonic() - t) * 10, 2), "ms per 512 forecasts", flush=True)
            del e
            gc.collect()
            torch.cuda.empty_cache()
    elif a.part == "default":
        e = Engine("bolt_tiny", 32, 1e-5)
        for s in a.sources:
            run(e, s, a.part, ("early", "late", "random", "windows"), (1.0,), every, 1000, future=True)
    elif a.part == "passes":
        e = Engine("bolt_tiny", 128, 1e-5)
        for s in a.sources:
            run(e, s, a.part, ("early",), D.SHARES, every, "passes")
            run(e, s, a.part, ("early96",), D.SHARES[1:], every, "passes")
    elif a.part == "sizes":
        for size in ("mini", "small", "base"):
            e = Engine(f"bolt_{size}", 128, 1e-5)
            for s in a.sources:
                run(e, s, a.part, ("early",), D.SHARES[2:], every, "passes")
            del e
            gc.collect()
            torch.cuda.empty_cache()
    elif a.part == "scratch":
        e = Engine("bolt_scratch", 128, 1e-3)
        for s in a.sources:
            run(e, s, a.part, ("windows", "windows_mixed"), (1.0,), range(2), "passes")
    else:
        e = Engine("c2", 256, 1e-6)
        for s in a.sources:
            run(e, s, a.part, ("early",), (1.0,), range(1), 1000)
    print("DONE", a.part, flush=True)

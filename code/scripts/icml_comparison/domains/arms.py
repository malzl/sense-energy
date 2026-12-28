"""Later-origin and sampled-window training on the eight datasets, for all three models.

`later` trains every target at the later origin only. `windows` draws a new origin for every
target at every epoch, uniformly over the positions with one full window before and after, and
puts the whole window that follows in the loss, as the fine-tuning code of common libraries
does. Splits, order of the targets, seeds, optimiser, batch size, epochs and the checkpoint rule
are those of the saved `fixed` and `alternate` fits, so the four schedules form one paired design.

    CUDA_VISIBLE_DEVICES=0 python -u arms.py t0 --check   # repeat saved fits, compare every score
    CUDA_VISIBLE_DEVICES=0 python -u arms.py t0           # run what is missing, resumes by file
"""

import argparse
import gc
import os
import time

import numpy as np
import torch

from panels import DAILY, OUT, SOURCES, fit, on_gpu, tr  # sets the import path for the rest
from target_counts import origins

NEW = ("later", "windows")
SAVED = (OUT, OUT.parent / "families")
DEST = OUT.parent / "domains_extra"
EPOCHS = fit.EPOCHS


def shape(src):
    """Readings before the earlier origin, between the origins and in the target."""
    return (56, 7, 7) if src in DAILY else (336, 15, 48)


def plan(train, seed, arm, ctx, lag, h):
    """Targets in training order, first reading after the origin, first lead and leads in the loss."""
    full = tr.order(train, seed, 64)
    ids = full[: len(full) // 4]
    if arm == "windows":
        size = lag + h
        pos = np.random.default_rng([77140, seed]).integers(size, ctx + 1, size=ids.shape)
        return ids, pos, np.zeros_like(ids), size
    if arm == "later":
        off = np.zeros_like(ids)
    else:
        off = origins(full, seed, arm)[: len(ids)] // 15 * lag
    return ids, ctx + lag - off, off, h


def bank(x, ids, pos, first, size, width, leads):
    """History aligned right in `width` columns, then `leads` readings with NaN outside the loss."""
    t = torch.as_tensor(ids, device=x.device)
    p = torch.as_tensor(pos, device=x.device)[..., None]
    o = torch.as_tensor(first, device=x.device)[..., None]
    row = x[t.clamp_min(0)]
    col = p + torch.arange(-width, 0, device=x.device)
    hist = torch.where(col >= 0, row.gather(2, col.clamp_min(0)), torch.nan)
    lead = torch.arange(leads, device=x.device)
    ok = (lead >= o) & (lead < o + size) & (t >= 0)[..., None]
    y = torch.where(ok, row.gather(2, (p + lead).clamp_max(x.size(1) - 1)), torch.nan)
    assert torch.equal(hist.isfinite().sum(-1), p[..., 0])
    assert torch.equal(y.isfinite().sum(-1), size * (t >= 0))
    return torch.cat([hist, y], -1)


def masked_loss(q, h, y, tau):
    """The loss of fit.Engine for any set of leads: missing readings carry no weight."""
    ok = y.isfinite()
    sd = (h - torch.nanmean(h, 1, keepdim=True)).square().nanmean(1).sqrt().clamp_min(0.01)
    d = torch.where(ok[..., None], y.nan_to_num()[..., None] - q, 0.0) / sd[:, None, None]
    cost = 2 * torch.maximum(tau * d, (tau - 1) * d).mean(2).sum(1) / ok.sum(1).clamp_min(1)
    used = ok.any(1)
    return (used * cost).sum() / used.sum()


class Masked:
    """Mixin for the TimesFM and T0 engines: the batch carries every lead, NaN where unused."""

    def step(self):
        if self.batch.size(1) != self.width + self.out:  # first call, before the graph exists
            self.batch = torch.randn(128, self.width + self.out, device="cuda")
            self.batch[:, :8] = torch.nan
        h, y = self.batch.split([self.width, self.out], 1)
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = self.m(h)[:, : self.out]
        loss = masked_loss(q, h, y, self.tau)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        return loss

    def snapshot(self):
        return {k: v.detach().clone() for k, v in self.m.net.state_dict().items()}


def engine(name, daily):
    if name == "bolt":
        import bolt

        e = bolt.Engine(daily)
        e.net, e.width, e.out = e.model, 351, 64
        lag, h = (7, 7) if daily else (15, 48)
        e.scores = lambda x, sc: e.score(bolt.padded(x, daily), sc, [lag, 0], "lead", h)
        return e
    if daily:
        import weekly

        base = weekly.WeeklyEngine
    else:
        base = fit.Engine
    kind = type("Engine", (Masked, base), dict(width=64 if daily else 352, out=14 if daily else 63))
    e = kind(name)
    e.net, e.scores = e.m.net, e.score
    return e


def one(eng, x, sc, z, scz, split, rows, seed, base, later):
    train, val, test, _ = split
    eng.reset(seed)
    scores, best, state, loss = [base], 0, eng.initial, []
    for ep, batches in enumerate(rows.reshape(16, -1, 128, eng.width + eng.out), 1):
        eng.net.train()
        for b in batches:
            eng.batch.copy_(b)
            eng.graph.replay()
            loss.append(eng.loss.detach().clone())
        if ep in EPOCHS:
            scores.append(eng.scores(x, sc))
            if scores[-1][val].mean() < scores[best][val].mean():
                best = len(scores) - 1
                state = {k: v.detach().clone() for k, v in eng.net.state_dict().items()}
    trace = torch.stack(loss).cpu().numpy()
    assert np.isfinite(trace).all()
    assert all(s["step"].item() == len(loss) for s in eng.opt.state.values())
    eng.net.load_state_dict(state)
    np.testing.assert_allclose(eng.scores(x, sc), scores[best], rtol=1e-6)
    return dict(
        cr=np.stack(scores),
        best=best,
        epochs=EPOCHS,
        future=eng.scores(z, scz) if best else later,
        train=train,
        val=val,
        test=test,
        seed=seed,
        loss=trace,
    )


def saved(name):
    return next(d / name for d in SAVED if (d / name).exists())


def gap(cr, train, test):
    a, b = (cr[:, m].astype(float).mean(1) for m in (train, test))
    return 100 * (a[:, 1] / a[:, 0] - b[:, 1] / b[:, 0])


def run(name, sources, arms, check):
    if name == "bolt":
        tr.prepare()
        torch.cuda.set_per_process_memory_fraction(0.10)
    else:
        fit.prepare(name)
        torch.cuda.set_per_process_memory_fraction(0.52 if name == "t3" else 0.32)
    DEST.mkdir(exist_ok=True)
    for daily in (False, True):
        chosen = [s for s in sources if (s in DAILY) == daily]
        if check:
            chosen = chosen[:1]
        if not chosen:
            continue
        eng = engine(name, daily)
        for src in chosen:
            x, sc, z, scz = on_gpu(src)
            eng.reset(1)
            base, later = eng.scores(x, sc), eng.scores(z, scz)
            with np.load(saved(f"{name}-{src}-base.npz")) as f:
                np.testing.assert_allclose(base, f["cr"], rtol=2e-5, atol=2e-5)
            for r in range(1 if check else 4):
                for i in range(1 if check else 5):
                    split = tr.split(len(x), r, i)
                    for arm in fit.ARMS if check else arms:
                        path = DEST / f"{name}-{src}-{r}-{i}-{arm}.npz"
                        if path.exists() and not check:
                            continue
                        tic = time.monotonic()
                        rows = bank(x, *plan(split[0], split[3], arm, *shape(src)), eng.width, eng.out)
                        res = one(eng, x, sc, z, scz, split, rows, split[3], base, later)
                        took = round(time.monotonic() - tic, 1)
                        if check:
                            with np.load(saved(path.name)) as f:
                                far = np.abs(res["cr"] / f["cr"] - 1).max()
                                g = gap(res["cr"], split[0], split[2]), gap(f["cr"], split[0], split[2])
                                same = res["best"] == f["best"]
                            print(path.stem, "largest relative difference", far, "best epoch equal", same)
                            print("  gap now  ", g[0].round(3), "\n  gap saved", g[1].round(3), flush=True)
                            assert np.abs(g[0] - g[1]).max() < 0.1
                        else:
                            tr.save(path, **res)
                            print(path.name, "epoch", EPOCHS[res["best"]], took, time.strftime("%H:%M:%S"), flush=True)
                        del rows, res
                        gc.collect()
        del eng
        gc.collect()
        torch.cuda.empty_cache()
    print("DONE", name, "check" if check else arms, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=("bolt", "t3", "t0"))
    ap.add_argument("--datasets", nargs="+", default=list(SOURCES), choices=SOURCES)
    ap.add_argument("--arms", nargs="+", default=list(NEW), choices=NEW)
    ap.add_argument("--check", action="store_true", help="repeat saved fits and compare")
    a = ap.parse_args()
    os.umask(0o077)
    run(a.model, a.datasets, a.arms, a.check)

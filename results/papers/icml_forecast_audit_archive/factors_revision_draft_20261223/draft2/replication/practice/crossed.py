"""Follow-up to CONFIRM.md: do the wide gaps of TimesFM 2.5 come from the model or from the data?

    CUDA_VISIBLE_DEVICES=0 python -u crossed.py bolt       # Chronos-Bolt Tiny on the two confirmation datasets
    CUDA_VISIBLE_DEVICES=0 python -u crossed.py tfm25      # TimesFM 2.5 on the electricity data of the main text
    python crossed.py report                               # aggregates only
Finished fits are skipped. Losses per day stay in the private results folder.
"""

import gc
import os
import sys
import time

import confirm as C
import design as D
import numpy as np
import torch
import turns

OUT = D.OUT / "crossed"
STAGES = (1, 2, 4, 8)
SHARES = (0.25, 0.0625)  # of the days in SENSE and Portugal, the subsets of study B
BATCH, RATE = 128, 1e-5


def rows(x, ids, miss, ctx, end, h):
    """Rows for fits.Engine: history aligned right in 351 columns, 64 leads, NaN outside of the target day."""
    t, m = torch.as_tensor(ids, device=x.device), torch.as_tensor(miss, device=x.device)
    r = x[t.clamp_min(0)]
    hist = x.new_full((len(t), 351), torch.nan)
    hist[:, -ctx:] = r.gather(1, end - m[:, None] + torch.arange(-ctx, 0, device=x.device))
    lab = x.new_full((len(t), 64), torch.nan)
    lab.scatter_(1, m[:, None] + torch.arange(h, device=x.device), r[:, end:])
    lab[t < 0] = torch.nan
    return torch.cat([hist, lab], 1)


@torch.no_grad()
def score_bolt(eng, x, scale, ctx, end, h, early):
    from transfer import crps

    eng.net.eval()
    out = []
    for m in (early, 0):
        part = []
        for r in x.split(len(eng.x)):
            eng.x.fill_(torch.nan)
            eng.x[: len(r), -ctx:].copy_(r[:, end - m - ctx : end - m])
            eng.infer.replay()
            part.append(crps(eng.q[: len(r), :, m : m + h], r[:, end:]))
        out.append(torch.cat(part))
    z = torch.stack(out, 1).double().cpu().numpy() * 100 / scale[:, None]
    assert np.isfinite(z).all()
    return z.astype("f")


def save(path, tic, **values):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **values)
    tmp.replace(path)
    print(path.stem, "N", values["n"], "steps", values["steps"], round(time.monotonic() - tic, 1), "s", time.strftime("%H:%M:%S"), flush=True)
    gc.collect()
    turns.pause()


def bolt():
    """Data, folds, seeds, order and origins of confirm.py, with the model and the loss of study B."""
    import fits

    eng = fits.Engine("bolt_tiny", BATCH, RATE)
    for src in C.FOLDER:
        x, sc, j, day = C.data(src)["train"]
        gx = torch.tensor(x, device="cuda")
        for rep in range(C.REPS):
            group = D.groups(day - C.FIRST, 100 + rep)
            for fold in range(D.FOLDS):
                path = OUT / f"{src}-bolt_tiny-1-{rep}-{fold}.npz"
                if path.exists():
                    continue
                tic = time.monotonic()
                train, test = C.split(day, group, fold)
                seed = 100 + 10 * rep + fold
                eng.reset(seed)
                ids = D.order(np.flatnonzero(train), seed, max(STAGES), BATCH)
                cr = [score_bolt(eng, gx, sc, C.CTX, C.END, C.H, C.EARLY)]
                for p in range(max(STAGES)):
                    eng.train([rows(gx, i, np.full(len(i), C.EARLY), C.CTX, C.END, C.H) for i in ids[p]])
                    if p + 1 in STAGES:
                        cr.append(score_bolt(eng, gx, sc, C.CTX, C.END, C.H, C.EARLY))
                save(path, tic, cr=np.stack(cr), train=train, test=test, n=train.sum(), steps=ids.shape[0] * ids.shape[1])


def half_hourly():
    """The confirmation engine with the windows of the main text: 336 half hours, update 15 readings later."""
    C.CTX, C.H, C.END, C.EARLY = D.CTX, D.H, D.END, D.LAG


def tfm25(reps=1):
    half_hourly()
    eng = C.Engine()
    for src in D.SOURCES:
        x, sc, j, _, day = D.electricity(src)
        gx = torch.tensor(x, dtype=torch.float32, device="cuda")
        floor = torch.tensor(0.01 * sc, dtype=torch.float32, device="cuda")
        for rep in range(reps):
            group, u = D.groups(day, rep), D.rank(j, rep)
            ev = np.flatnonzero(u < min(D.SHARES))
            ex = gx[torch.as_tensor(ev, device="cuda")]
            for fold in range(D.FOLDS):
                train, test = D.split(day, group, fold)
                seed = 10 * rep + fold
                for share in SHARES:
                    path = OUT / f"{src}-tfm25-{share:g}-{rep}-{fold}.npz"
                    if path.exists():
                        continue
                    tic = time.monotonic()
                    eng.reset(seed)
                    chosen = np.flatnonzero(train & (u < share))
                    ids = D.order(chosen, seed, max(STAGES), BATCH)
                    miss = np.full(ids.shape, C.EARLY)
                    cr = [eng.score(ex, sc[ev], (C.EARLY, 0))]
                    for p in range(max(STAGES)):
                        eng.train(gx, floor, ids[p], miss[p])
                        if p + 1 in STAGES:
                            cr.append(eng.score(ex, sc[ev], (C.EARLY, 0)))
                    save(path, tic, cr=np.stack(cr), ids=ev, train=train[ev], test=test[ev], n=len(chosen), steps=ids.shape[0] * ids.shape[1])


def pooled(src, model, share, reps, g, day):
    """Per repetition, losses in-sample and held out for every stage and both origins, with trust and day."""
    parts, n, steps = [], [], []
    for rep in range(reps):
        inn = out = a = b = 0
        for fold in range(D.FOLDS):
            path = OUT / f"{src}-{model}-{share:g}-{rep}-{fold}.npz"
            if not path.exists():
                return None
            with np.load(path) as f:
                z = f["cr"].astype(float).transpose(1, 0, 2).reshape(f["cr"].shape[1], -1)
                tr, te, ids = f["train"], f["test"], f["ids"] if "ids" in f else np.arange(len(day))
                n.append(int(f["n"]))
                steps.append(int(f["steps"]))
            assert not (tr & te).any()
            inn, out, a, b = inn + z * tr[:, None], out + z * te[:, None], a + tr.astype(int), b + te
        assert (a >= 2).all() and (b == 1).all()
        parts.append((np.concatenate([inn / a[:, None], out], 1), g[ids], day[ids]))
    return parts, n, steps


def report():
    import pandas as pd
    from confirm_report import backtest
    from report import TABLES, band, draws

    table = []
    studies = [(src, "bolt_tiny", 1, C.REPS) for src in C.FOLDER] + [(src, "tfm25", f, 1) for src in D.SOURCES for f in SHARES]
    for src, model, share, reps in studies:
        if model == "bolt_tiny":
            _, _, g, day = C.data(src)["train"]
        else:
            _, _, _, g, day = D.electricity(src)
        got = pooled(src, model, share, reps, g, day)
        if got is None:
            print("incomplete", src, model, share)
            continue
        parts, n, steps = got
        inn, out = np.split(draws(parts, None), 2, axis=1)
        for k, passes in enumerate((0, *STAGES)):
            c = slice(2 * k, 2 * k + 2)
            v = backtest(np.c_[inn[:, c], out[:, c]]) | dict(in_early=inn[:, 2 * k], out_early=out[:, 2 * k], out_late=out[:, 2 * k + 1])
            table += [[src, model, share, reps, passes, m, *band(z, reps)] for m, z in v.items()]
            if passes:
                r = table[-len(v) + list(v).index("gap")]
                print(f"{src:8s}{model:10s}{share:<8g}{passes} passes: gap {r[6]:.1f} [{r[7]:.1f}, {r[8]:.1f}]", "targets", min(n), max(n), "steps", max(steps))
    d = pd.DataFrame(table, columns=["src", "model", "share", "reps", "passes", "metric", "value", "lo", "hi", "min_run", "max_run"])
    d.to_csv(TABLES / "crossed.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "report":
        report()
    else:
        assert torch.cuda.device_count() == 1
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.cuda.set_per_process_memory_fraction(0.4)
        OUT.mkdir(parents=True, exist_ok=True)
        {"bolt": bolt, "tfm25": tfm25}[sys.argv[1]]()
        print("DONE", flush=True)

"""Default Chronos-2 optimisation with the same target days and validation rule as Bolt."""

import argparse
import hashlib
import os
import time
import numpy as np
import torch
import forecast_transfer as ft
import update_grid as ug

OUT = ft.OUT.parent / "issue_c2_exact"
ARMS = ("incumbent", "uniform", "midnight", "native")
TIMES = np.arange(335, 352)
VAL = np.array([336, 351])
BS = 256
STEPS = 1000


def plan(n, seed, arm):
    # Independent series per draw and uniform start among legal 63-step windows.
    rng = np.random.default_rng([seed, 7002])
    ids = rng.integers(n, size=(STEPS, BS))
    if arm == "native":
        pos = rng.integers(63, 337, size=ids.shape)
    elif arm == "uniform":
        pos = rng.integers(335, 352, size=ids.shape)
    else:
        pos = np.full_like(ids, ft.POSITION[arm])
    return ids, pos


def bank(v, ids, pos, arm):
    # Right align the available history, keeping masked columns and four output patches.
    buf = []
    for ii, pp in zip(np.array_split(ids, 20), np.array_split(pos, 20), strict=True):
        x = v[torch.as_tensor(ii.ravel(), device=v.device)]
        k = torch.as_tensor(pp.reshape(-1, 1), device=v.device)
        h = k + torch.arange(-351, 0, device=v.device)
        context = torch.where(h >= 0, x.gather(1, h.clamp_min(0)), torch.nan)
        y = k + torch.arange(64, device=v.device)
        ok = y < k + 63 if arm == "native" else (y >= 351) & (y < 399)
        labels = torch.where(ok, x.gather(1, y.clamp_max(398)), torch.nan)
        assert torch.all(context.isfinite().sum(1) == k.flatten())
        assert torch.all(labels.isfinite().sum(1) == (63 if arm == "native" else 48))
        if arm != "native":
            assert torch.equal(labels[ok].view(-1, 48), x[:, -48:])
        buf.append(torch.cat([context, labels], dim=-1))
    return torch.cat(buf).view(-1, BS, 415)


class Run(ug.Engine):
    def __init__(self):
        ug.WEIGHTS = torch.tensor([0.15] + [0.1] * 7 + [0.15], device="cuda")
        super().__init__("c2", bs=BS, ev=64)
        self.rates = torch.arange(STEPS, 0, -1, device="cuda", dtype=torch.float32) * 1e-9
        self.snapshot = {k: v.clone() for k, v in self.initial.items()}
        self.rows = torch.randn(128, 399, device="cuda")
        self.starts = torch.full((128,), 336, device="cuda", dtype=torch.long)
        self.net.eval()
        with torch.no_grad():
            for _ in range(3):
                self.apply()
            self.infer = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.infer):
                self.values = self.apply()
            self.infer.replay()
            torch.testing.assert_close(self.apply(), self.values)
            probe = torch.randn(128, 399, device="cuda")
            ref = self.evaluate(probe, np.ones(128))
            scores = self.curves(probe, np.ones(128), VAL)
            np.testing.assert_allclose(scores, ref, rtol=2e-5, atol=2e-5)
            # Changing other examples at the same batch positions cannot affect this forecast.
            probe[1:] = torch.randn_like(probe[1:]) * 900
            probe[0, 336:351] = 1.0e5
            z = self.curves(probe, np.ones(128), VAL)
            np.testing.assert_allclose(z[0, 0], scores[0, 0], rtol=0, atol=0)
            again = self.curves(probe[:97], np.ones(97), np.array([336]))
            np.testing.assert_allclose(again[0, 0], scores[0, 0], rtol=0, atol=0)
        print("SCORES VERIFIED", flush=True)

    def apply(self):
        col = self.starts[:, None] + torch.arange(-351, 0, device="cuda")
        x = torch.where(col >= 0, self.rows.gather(1, col.clamp_min(0)), torch.nan)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = ug.predict(self.net, "c2", x)
        offset = 351 - self.starts[:, None] + torch.arange(48, device="cuda")
        pred = (
            q.float()
            .transpose(1, 2)
            .gather(1, offset[:, :, None].expand(-1, -1, 9))
            .sort(-1)
            .values
        )
        w = ug.WEIGHTS
        return (
            (((pred - self.rows[:, 351:, None]).abs() - pred * (2 * w.cumsum(0) - 1 - w)) * w)
            .sum(-1)
            .mean(-1)
        )

    @torch.no_grad()
    def curves(self, x, scale, times=TIMES):
        self.net.eval()
        m = len(times)
        n = m * len(x)
        output = torch.empty(n, device="cuda")
        pos = torch.as_tensor(times, device="cuda").repeat_interleave(len(x))
        ids = torch.arange(len(x), device="cuda").repeat(m)
        for a in range(0, n, len(self.rows)):
            b = min(n, a + len(self.rows))
            if b - a < len(self.rows):
                self.rows.fill_(1)
                self.starts.fill_(336)
            self.rows[: b - a].copy_(x.index_select(0, ids[a:b]))
            self.starts[: b - a].copy_(pos[a:b])
            self.infer.replay()
            output[a:b].copy_(self.values[: b - a])
        return output.view(m, len(x)).T.cpu().numpy().astype(float) * 100 / scale[:, None]

    def fit_one(self, src, rep, fold, arm, data, path):
        clock = time.monotonic()
        x, norm, future, scale = data
        train, val, test, seed = ft.design(len(x) // 2, rep, fold)
        vi = val.repeat(2)
        valid = x[torch.as_tensor(vi, device=x.device)]
        ids, pos = plan(train.sum() * 2, seed, arm)
        batches = bank(x[torch.as_tensor(train.repeat(2), device=x.device)], ids, pos, arm)
        self.reset(seed)
        trace = []
        log = torch.empty((STEPS, 2), device="cuda")
        for s in range(STEPS + 1):
            if s % 100 == 0:
                v = np.column_stack(
                    [self.curves(valid, norm[vi], np.array([t]))[:, 0] for t in VAL]
                ).mean()
                assert np.isfinite(v)
                if not trace or v < min(trace):
                    at = s
                    for k, t in self.net.state_dict().items():
                        self.snapshot[k].copy_(t)
                trace.append(v)
                self.net.train()
                if s in (100, 500, 1000):
                    print(path.stem, s, round(v, 5), round(time.monotonic() - clock, 1), flush=True)
            if s == STEPS:
                break
            self.x.copy_(batches[s])
            self.lr.copy_(self.rates[s])
            self.graph.replay()
            log[s].copy_(self.loss)
        assert max(state["step"].item() for state in self.opt.state.values()) == STEPS
        assert torch.isfinite(log).all() and at == np.argmin(trace) * 100
        self.net.load_state_dict(self.snapshot)
        # The same validation records occupy the same slots at selection and verification.
        # Score one issue time at a time. This also fixes the positions of all other cases.
        cr = np.empty((len(x), len(TIMES)))
        for take in [vi, ~vi]:
            block = x[torch.as_tensor(take, device=x.device)]
            cr[take] = np.column_stack(
                [self.curves(block, norm[take], np.array([t]))[:, 0] for t in TIMES]
            )
        np.testing.assert_allclose(cr[vi][:, [1, -1]].mean(), min(trace), rtol=3e-6, atol=3e-6)
        fc = self.curves(future, scale)
        assert np.isfinite(cr).all() and np.isfinite(fc).all()
        used = np.bincount(pos[:at].ravel(), minlength=352)
        write(
            path,
            src=src,
            rep=rep,
            fold=fold,
            arm=arm,
            seed=seed,
            train=train,
            test=test,
            val=val,
            trace=trace,
            at=at,
            cr=cr.astype("f"),
            future=fc.astype("f"),
            times=TIMES,
            used=used,
            order=hashlib.sha256(ids.tobytes()).hexdigest(),
        )
        print(
            "SAVED",
            path.stem,
            at,
            round(time.monotonic() - clock, 1),
            round(torch.cuda.max_memory_reserved() / 1e9, 1),
            flush=True,
        )


def write(path, **values):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez(f, **values)
    temp.replace(path)


def run(cfg):
    torch.set_num_threads(1)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") in ("0", "1") and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.78)
    torch.set_float32_matmul_precision("high")
    (OUT / "folds").mkdir(parents=True, exist_ok=True)
    data = {}
    for src in cfg.sources:
        raw, norm, _, _, days = ft.ordered(src)
        seq, idx, scale, _, later = ft.later(src)
        assert days.max() * 48 + 47 < later.min() * 48 - 351

        def tensor(a):
            return torch.as_tensor(a.reshape(-1, 399), dtype=torch.float32, device="cuda")

        data[src] = (tensor(raw), norm.repeat(2), tensor(seq)[: len(idx)], scale)
    eng = Run()
    for src in cfg.sources:
        if cfg.part is not None and (src == "uci") != cfg.part:
            continue
        p = OUT / f"{src}-initial.npz"
        if not p.exists():
            fc = eng.curves(*data[src][2:])
            assert np.isfinite(fc).all()
            write(p, future=fc.astype("f"), times=TIMES)
            print("INITIAL", src, fc.mean(0), flush=True)
    for rep in range(4):
        for i in range(5):
            for src in cfg.sources:
                if cfg.part is not None and (rep + i + (src == "uci")) % 2 != cfg.part:
                    continue
                for arm in ARMS:
                    path = OUT / "folds" / f"{src}-r{rep}-f{i}-{arm}.npz"
                    if not path.exists():
                        eng.fit_one(src, rep, i, arm, data[src], path)


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, choices=[0, 1])
    ap.add_argument("--sources", nargs="+", choices=ft.SOURCES, default=list(ft.SOURCES))
    run(ap.parse_args())

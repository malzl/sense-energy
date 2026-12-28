"""Local fine-tuning and scoring. Do not publish files with individual scores."""

from models import Model, OUT, context, prepare, tr, torch, np
from target_counts import origins
import argparse
import gc
import time

EPOCHS = (0, 1, 2, 4, 8, 16)
ARMS = ("fixed", "alternate")


def bank(x, train, seed, arm):
    full = tr.order(train, seed, 64)
    off = origins(full, seed, arm)[: len(full) // 4]
    idx = full[: len(full) // 4]
    for k in [0, 15]:
        cnt = np.bincount(idx[(idx >= 0) & (off == k)], minlength=len(x))
        assert np.array_equal(cnt, train * (8 if arm == "alternate" else 16 * (k == 15)))
    ix = torch.as_tensor(idx, device=x.device)
    delay = torch.as_tensor(off, device=x.device)
    h = context(x)[ix.clamp_min(0), (delay == 0).long()]
    assert torch.equal(h.isfinite().sum(-1), 351 - delay)
    y = x[ix.clamp_min(0), 351:]
    return torch.cat([h, y, delay[..., None], (ix >= 0)[..., None]], -1)


class Engine:
    def __init__(self, name):
        self.m = Model(name)
        if name == "t3":
            import running

            running.install()
        self.m.check()
        if name == "t0":
            # The public predictor infers this known boundary by a host read.
            # Supply it explicitly, as in the aligned patcher API.
            self.m.net._backbone_original = self.m.net._backbone
            self.m.net._backbone = lambda x: self.m.net._backbone_original(x, context_end=352)
            self.m.check()
        self.params = list(self.m.net.parameters())
        self.initial = self.snapshot()
        self.opt = torch.optim.AdamW(
            self.params, lr=1e-5, weight_decay=0, fused=True, capturable=True
        )
        self.tau = torch.arange(1, 10, device="cuda") / 10
        self.leads = torch.arange(48, device="cuda")
        self.batch = torch.randn(128, 402, device="cuda")
        self.batch[:, :16] = torch.nan
        self.batch[:, 400] = 15
        self.batch[:, 401] = 1
        self.m.net.train()
        for _ in range(3):
            assert self.step().isfinite()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.loss = self.step()
        self.graph.replay()
        assert self.loss.isfinite()
        self.m.net.eval()
        self.eval_x = context(torch.randn(128, 399, device="cuda"))[:, 0].contiguous()
        with torch.no_grad():
            for _ in range(3):
                self.predict()
            self.ev = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.ev):
                self.q = self.predict()
            self.reset(162)
            self.ev.replay()
            torch.testing.assert_close(self.q, self.predict(), rtol=0, atol=0)
            q = self.q.clone()
            self.graph.replay()
            self.ev.replay()
            assert self.loss.isfinite() and (self.q - q).abs().mean().item() > 0
            self.reset(162)
            self.ev.replay()
            torch.testing.assert_close(q, self.q, rtol=0, atol=0)
        print(
            "Graph, weight update and reset verified. GB reserved",
            torch.cuda.memory_reserved() / 1e9,
        )

    def predict(self):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.m(self.eval_x)

    def snapshot(self):
        return {k: v.detach().cpu().clone() for k, v in self.m.net.state_dict().items()}

    def reset(self, seed):
        self.m.net.load_state_dict(self.initial)
        for state in self.opt.state.values():
            for a in state.values():
                a.zero_()
        torch.manual_seed(seed + 40100)

    def step(self):
        h = self.batch[:, :352]
        y = self.batch[:, 352:400]
        leads = self.batch[:, 400, None].long() + self.leads[None, :]
        weight = self.batch[:, 401]
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = self.m(h)
        q = q.gather(1, leads[:, :, None].expand(-1, -1, 9))
        sd = (h - torch.nanmean(h, 1, keepdim=True)).square().nanmean(1).sqrt().clamp_min(0.01)
        d = (y[:, :, None] - q) / sd[:, None, None]
        cost = 2 * torch.maximum(self.tau * d, (self.tau - 1) * d).mean((1, 2))
        loss = (weight * cost).sum() / weight.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        return loss

    @torch.no_grad()
    def score(self, x, scale):
        self.m.net.eval()
        ctx = context(x)
        scores = []
        for i, k in enumerate([15, 0]):
            pieces = []
            for h, y in zip(ctx[:, i].split(128), x[:, 351:].split(128), strict=True):
                self.eval_x[: len(h)].copy_(h)
                self.ev.replay()
                pieces.append(tr.crps(self.q[: len(h), k : k + 48].transpose(1, 2), y))
            scores.append(torch.cat(pieces))
        v = torch.stack(scores, 1).cpu().numpy() * 100 / scale[:, None]
        assert v.shape == (len(x), 2) and np.isfinite(v).all()
        return v.astype("f")


def run(name, srcs, rep, folds):
    prepare(name)
    engine = Engine(name)
    for src in srcs:
        x, sc, z, scz = tr.data(src)
        engine.reset(1)
        p0 = OUT / f"{name}-{src}-base.npz"
        base = engine.score(x, sc)
        if not p0.exists():
            tr.save(p0, cr=base, future=engine.score(z, scz))
        with np.load(p0) as f:
            np.testing.assert_allclose(base, f["cr"], rtol=1.0e-6)
            future0 = f["future"]
        for r in rep:
            for i in folds:
                train, val, test, seed = tr.split(len(x), r, i)
                for arm in ARMS:
                    path = OUT / f"{name}-{src}-{r}-{i}-{arm}.npz"
                    if path.exists():
                        continue
                    tic = time.monotonic()
                    engine.reset(seed)
                    batches = bank(x, train, seed, arm).reshape(16, -1, 128, 402)
                    scores = [base]
                    best = 0
                    state = engine.initial
                    loss = []
                    for ep, batches_ep in enumerate(batches, 1):
                        engine.m.net.train()
                        for batch in batches_ep:
                            engine.batch.copy_(batch)
                            engine.graph.replay()
                            loss.append(engine.loss.detach().clone())
                        if ep in EPOCHS:
                            assert torch.stack(loss).isfinite().all(), (ep, "nonfinite loss")
                            scores.append(engine.score(x, sc))
                            if scores[-1][val].mean() < scores[best][val].mean():
                                best = len(scores) - 1
                                state = engine.snapshot()
                    steps = torch.stack([s["step"] for s in engine.opt.state.values()])
                    assert (steps == len(loss)).all()
                    losses = torch.stack(loss).cpu().numpy()
                    assert np.isfinite(losses).all()
                    engine.m.net.load_state_dict(state)
                    np.testing.assert_allclose(engine.score(x, sc), scores[best], rtol=1.0e-6)
                    future = engine.score(z, scz) if best else future0
                    tr.save(
                        path,
                        cr=np.stack(scores),
                        best=best,
                        epochs=EPOCHS,
                        future=future,
                        train=train,
                        val=val,
                        test=test,
                        seed=seed,
                        loss=losses,
                    )
                    print(
                        path.name,
                        "epoch",
                        EPOCHS[best],
                        round(time.monotonic() - tic, 2),
                        "s",
                        time.strftime("%H:%M:%S"),
                    )
                    del state
                    gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["t0", "t3"])
    ap.add_argument("--datasets", nargs="+", default=["sense", "uci"])
    ap.add_argument("--reps", nargs="+", type=int, default=list(range(4)))
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    a = ap.parse_args()
    run(a.name, a.datasets, a.reps, a.folds)

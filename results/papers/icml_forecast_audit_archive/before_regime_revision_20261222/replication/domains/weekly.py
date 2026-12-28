"""Short contexts and a seven-day horizon. Reuse the full validation and fold loop."""

from panels import OUT, DAILY, tr, fit, on_gpu
from backends import Model, LEVELS
import torch
import torch.nn.functional as F
import numpy as np
from target_counts import origins
import sys


def ctx(x):
    return torch.stack([F.pad(x[:, :i], (64 - i, 0), value=torch.nan) for i in [56, 63]], 1)


def bank(x, train, seed, arm):
    full = tr.order(train, seed, 64)
    offsets = origins(full, seed, arm)[: len(full) // 4] // 15 * 7
    idx = full[: len(full) // 4]
    for k in (0, 7):
        cnt = np.bincount(idx[(idx >= 0) & (offsets == k)], minlength=len(x))
        assert np.array_equal(cnt, train * (8 if arm == "alternate" else 16 * (k == 7)))
    ids = torch.as_tensor(idx, device=x.device)
    lag = torch.as_tensor(offsets, device=x.device)
    h = ctx(x)[ids.clamp_min(0), (lag == 0).long()]
    y = x[ids.clamp_min(0), 63:]
    assert torch.equal(h.isfinite().sum(-1), 63 - lag)
    # The standard fit loop reserves space for the longer context and horizon.
    vals = torch.cat([h, y, lag[..., None], (ids >= 0)[..., None]], -1)
    return F.pad(vals, (0, 402 - vals.size(-1)))


class WeeklyModel(Model):
    def __call__(self, h):
        if self.name == "t3":
            return super().__call__(h)[:, :14]
        mask = F.pad(h.isnan().to(torch.int8), (0, 32), value=4)
        padded = mask == 1
        series = self.series(
            F.pad(h.nan_to_num(), (0, 32)),
            mask,
            torch.where(padded, -1, torch.arange(len(h), device=h.device)[:, None]),
            -padded.long(),
        )
        return self.net._predict_step(series, 32)[:, :14, 2:20:2].float()

    @torch.no_grad()
    def check_short(self):
        x = (torch.randn((8, 70), device="cuda") * 0.1 + 2) * torch.arange(1, 9, device="cuda")[
            :, None
        ]
        # Include a flat series. Zero counts are frequent in some applications.
        x[0] = 0
        c = ctx(x)
        for k, history in enumerate([56, 63]):
            h = x[:, :history]
            horizon = 70 - history
            if self.name == "t3":
                q = list(
                    self.api.predict_batch(
                        list(h.cpu().numpy()), horizon=horizon, return_quantiles=True
                    )
                )
                official = torch.tensor(np.stack([o.quantiles for o in q]), device="cuda").reshape(
                    8, horizon, 9
                )
            else:
                official = self.net.predict(h, horizon=horizon, quantile_levels=LEVELS).quantiles
            ours = self(c[:, k])[:, :horizon].sort(-1).values
            print(history, "max absolute deviation", (official - ours).abs().max().item())
            torch.testing.assert_close(official.float(), ours, rtol=3e-5, atol=5e-5)
        h = c[torch.arange(8), torch.arange(8) % 2]
        q = self(h)
        h[2:] = torch.randn_like(h[2:])
        torch.testing.assert_close(q[:2], self(h)[:2], rtol=1e-5, atol=1e-5)
        print("batch isolation passed")


class WeeklyEngine(fit.Engine):
    def __init__(self, name):
        self.m = WeeklyModel(name)
        if name == "t3":
            import running

            running.install()
        if name == "t0":
            f = self.m.net._backbone
            self.m.net._backbone = lambda x: f(x, context_end=64)
        self.m.check_short()
        self.params = list(self.m.net.parameters())
        self.initial = self.snapshot()
        self.opt = torch.optim.AdamW(
            self.params, lr=1e-5, weight_decay=0, fused=True, capturable=True
        )
        self.tau = torch.arange(1, 10, device="cuda") / 10
        self.leads = torch.arange(7, device="cuda")
        self.batch = torch.randn(128, 402, device="cuda")
        self.batch[:, :8] = torch.nan
        self.batch[:, 71] = 7
        self.batch[:, 72] = 1
        self.m.net.train()
        for _ in range(3):
            assert self.step().isfinite()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.loss = self.step()
        self.graph.replay()
        assert self.loss.isfinite()
        self.m.net.eval()
        self.eval_x = ctx(torch.randn(128, 70, device="cuda"))[:, 0].contiguous()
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
        print("Update and reset verified. GB reserved", torch.cuda.memory_reserved() / 1e9)

    def snapshot(self):
        return {k: v.detach().clone() for k, v in self.m.net.state_dict().items()}

    def step(self):
        h = self.batch[:, :64]
        y = self.batch[:, 64:71]
        leads = self.batch[:, 71, None].long() + self.leads[None, :]
        weight = self.batch[:, 72]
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
        data = ctx(x)
        scores = []
        for i, k in enumerate([7, 0]):
            pieces = []
            for h, y in zip(data[:, i].split(128), x[:, 63:].split(128), strict=True):
                self.eval_x[: len(h)].copy_(h)
                self.ev.replay()
                pieces.append(tr.crps(self.q[: len(h), k : k + 7].transpose(1, 2), y))
            scores.append(torch.cat(pieces))
        v = torch.stack(scores, 1).cpu().numpy() * 100 / scale[:, None]
        assert v.shape == (len(x), 2) and np.isfinite(v).all()
        return v.astype("f")


if __name__ == "__main__":
    fit.OUT = OUT
    tr.data = on_gpu
    fit.Engine = WeeklyEngine
    fit.bank = bank
    datasets = sys.argv[2:] or DAILY
    assert set(datasets).issubset(DAILY)
    fit.run(sys.argv[1], datasets, range(4), range(5))

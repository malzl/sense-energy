"""How far does a target's own update lower its loss at each forecast origin?

First-order estimate of optimism from one fit. Each pass applies the gradient of target i once, so its own
contribution to the loss S_i at origin t is about
    (rate * clip / batch) * < grad S_i(t), grad l_i(s) / (sqrt(v) + eps) >
per pass, with l the training loss at the training origin s and v the second moment held by Adam. Summed
over passes this estimates the optimism at t without any held-out fit. The fits are those of the
eight-dataset study (repetition 0, fold 0, one training origin), and their losses are checked against the
saved ones.

    CUDA_VISIBLE_DEVICES=0 python gradients.py bolt        # or t0, t3
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import turns

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "code/scripts/icml_comparison" / d) for d in ("domains", "families", "transfer_views")]
import panels as P  # noqa: E402

tr, fit = P.tr, P.fit
OUT = ROOT / "results/experiments/icml_comparison/practice/gradients"
AT = (0, 1, 2, 4, 8, 16)


class Probe:
    """Losses of single targets for one model, at the training origin and at the later origin."""

    def __init__(self, name, engine, daily):
        self.name, self.e, self.daily = name, engine, daily
        self.lag, self.h = (7, 7) if daily else (15, 48)
        self.net = engine.model if name == "bolt" else engine.m.net
        self.params = [p for p in self.net.parameters() if p.requires_grad]

    def row(self, x, miss):
        """Model input for one target with `miss` readings unavailable."""
        if self.name == "bolt":
            wide = torch.nn.functional.pad(x, (288, 41), value=torch.nan) if self.daily else x
            h, y = tr.layout(wide, torch.tensor([miss], device=x.device), "lead", self.h)
            return (h[:, 288:] if self.daily else h), y
        both = fit.context(x) if not self.daily else P_weekly().ctx(x)
        return both[:, 0 if miss else 1], x[:, -self.h :]

    def quantiles(self, h, miss):
        if self.name == "bolt":
            return tr.forward(self.net, "bolt", h)[:, :, miss : miss + self.h]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = self.e.m(h)
        return q[:, miss : miss + self.h].transpose(1, 2)

    def train_loss(self, x, miss):
        h, y = self.row(x, miss)
        if self.name == "bolt":
            return tr.forward(self.net, "bolt", h, y)
        q = self.quantiles(h, miss).transpose(1, 2)
        sd = (h - torch.nanmean(h, 1, keepdim=True)).square().nanmean(1).sqrt().clamp_min(0.01)
        d = (y[:, :, None] - q) / sd[:, None, None]
        return 2 * torch.maximum(self.e.tau * d, (self.e.tau - 1) * d).mean()

    def score(self, x, miss, scale):
        h, _ = self.row(x, miss)
        return tr.crps(self.quantiles(h, miss), x[:, -self.h :])[0] * 100 / scale

    def grad(self, loss):
        return torch.autograd.grad(loss, self.params, allow_unused=True)

    def clip(self, rows):
        """Mean factor by which clipping to norm 1 scales the batch gradient. The gradient is summed over parts
        of a batch, which needs less memory than the whole batch at once."""
        c = []
        for b in rows:
            total = None
            for part in b.split(32):
                if self.name == "bolt":
                    at = 351 - self.e.length
                    loss = tr.forward(self.net, "bolt", part[:, at:351], part[:, 351:]) * len(part) / len(b)
                else:
                    w = 64 if self.daily else 352
                    h, y, leads = part[:, :w], part[:, w : w + self.h], part[:, w + self.h, None].long() + self.e.leads[None]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        q = self.e.m(h)
                    q = q.gather(1, leads[:, :, None].expand(-1, -1, 9))
                    sd = (h - torch.nanmean(h, 1, keepdim=True)).square().nanmean(1).sqrt().clamp_min(0.01)
                    d = (y[:, :, None] - q) / sd[:, None, None]
                    cost = 2 * torch.maximum(self.e.tau * d, (self.e.tau - 1) * d).mean((1, 2))
                    loss = (part[:, w + self.h + 1] * cost).sum() / b[:, w + self.h + 1].sum()
                g = [None if v is None else v.float() for v in self.grad(loss)]
                total = g if total is None else [v if u is None else u if v is None else u.add_(v) for u, v in zip(total, g, strict=True)]
                del g
            norm = torch.stack([g.norm() for g in total if g is not None]).norm().item()
            del total
            c.append(min(1.0, 1 / norm))
        return float(np.mean(c))

    def products(self, x, scale, root):
        """Inner products of the score gradients at both origins with the training gradient."""
        out = np.zeros((len(x), 2, 2))
        for i in range(len(x)):
            g = self.grad(self.train_loss(x[i : i + 1], self.lag))
            for k, miss in enumerate((self.lag, 0)):
                s = self.grad(self.score(x[i : i + 1], miss, float(scale[i])))
                pairs = [(a, b, r) for a, b, r in zip(s, g, root, strict=True) if a is not None and b is not None]
                out[i, k, 0] = sum((a.float() * b.float()).sum() for a, b, _ in pairs).item()
                if root[0] is not None:
                    out[i, k, 1] = sum((a.float() * b.float() / r).sum() for a, b, r in pairs).item()
        return out


def P_weekly():
    import weekly

    return weekly


def engine(name, daily):
    if name == "bolt":
        import bolt

        return bolt.Engine(daily)
    fit.prepare(name)
    # Single gradients and their scaling need more memory than a fit does.
    torch.cuda.set_per_process_memory_fraction(0.5 if name == "t0" else 0.62)
    if not daily:
        return fit.Engine(name)
    return P_weekly().WeeklyEngine(name)


def batches(name, daily, x, train, seed, arm="fixed"):
    if name == "bolt":
        import bolt

        return bolt.batches(x, train, seed, arm, *((7, 7) if daily else (15, 48))).reshape(16, -1, 128, 415)
    make = P_weekly().bank if daily else fit.bank
    return make(x, train, seed, arm).reshape(16, -1, 128, 402)


def fits(name, src):
    """The electricity fits of TimesFM and T0 are kept with the first study of these two models."""
    return fit.OUT if name != "bolt" and src in ("sense", "uci") else P.OUT


def losses(name, daily, eng, x, sc):
    if name != "bolt":
        return eng.score(x, sc)
    import bolt

    gap, h = (7, 7) if daily else (15, 48)
    return eng.score(bolt.padded(x, daily), sc, [gap, 0], "lead", h)


def main(name, n, sources):
    OUT.mkdir(parents=True, exist_ok=True)
    for daily in (False, True):
        todo = [s for s in P.SOURCES if (s in P.DAILY) == daily and s in sources]
        todo = [s for s in todo if not (OUT / f"{name}-{s}.npz").exists()]
        if not todo:
            continue
        eng = engine(name, daily)
        probe = Probe(name, eng, daily)
        for src in todo:
            tic = time.monotonic()
            x, sc, *_ = P.on_gpu(src)
            train, _, _, seed = tr.split(len(x), 0, 0)
            pick = np.random.default_rng(881208).permutation(np.flatnonzero(train))[:n]
            rows = batches(name, daily, x, train, seed)
            eng.reset(seed)
            net, opt = probe.net, eng.opt
            dots, cr, clip = [], [], []
            for ep in range(17):
                if ep in AT:
                    net.eval()
                    cr.append(losses(name, daily, eng, x, sc))
                    state = [opt.state[p] for p in probe.params]
                    done = state[0]["step"].item()
                    root = [(s["exp_avg_sq"] / (1 - 0.999**done)).sqrt().float() + 1e-8 if done else None for s in state]
                    if ep:
                        dots.append(probe.products(x[pick], sc[pick], root))
                        clip.append(probe.clip(rows[min(ep, 15), :3]))
                    if ep == 1:  # pretrained weights, scaled by the moments after the first pass
                        keep = {k: v.cpu() for k, v in net.state_dict().items()}
                        net.load_state_dict(eng.initial)
                        dots.insert(0, probe.products(x[pick], sc[pick], root))
                        clip.insert(0, probe.clip(rows[0, :3]))
                        net.load_state_dict(keep)
                    del root
                if ep == 16:
                    break
                net.train()
                for b in rows[ep]:
                    eng.batch.copy_(b)
                    eng.graph.replay()
            cr = np.stack(cr)
            with np.load(fits(name, src) / f"{name}-{src}-0-0-fixed.npz") as f:
                off = np.abs(cr - f["cr"]).max() / f["cr"].mean()
                assert np.array_equal(f["train"], train)
            tr.save(OUT / f"{name}-{src}.npz", dots=np.stack(dots), clip=clip, at=AT, cr=cr, train=train, pick=pick,
                    batches=rows.shape[1], drift=off)
            d = np.stack(dots).mean(1)
            print(name, src, "largest difference from the saved losses", f"{off:.1e}", "share at the later origin",
                  np.round(d[:, 1, 1] / d[:, 0, 1], 2), round(time.monotonic() - tic, 1), "s", flush=True)
            turns.pause()
        del eng, probe
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=("bolt", "t0", "t3"))
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--sources", nargs="+", default=list(P.SOURCES))
    a = ap.parse_args()
    if a.name == "bolt":
        tr.prepare()
        torch.cuda.set_per_process_memory_fraction(0.15)
    main(a.name, a.n, a.sources)
    print("DONE", flush=True)

"""Crossed fine-tuning experiment for the 16:30 versus midnight decision.

One fit per model, dataset, fold, input schedule and learning rate. The checkpoint is
chosen using validation losses only. No weights or raw readings are written to disk.
"""

import argparse
import copy
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from allocation import DEST, network
from common import Quantiles, assignment
from forward import later, ordered
from refit_study import REG
from torch.nn import functional as F

OUT = DEST / "update_grid"
MODELS = ("bolt_tiny", "bolt_mini", "c2", "c2_lora", "ttm", "linear", "patch")
SCHEDULES = (
    "early",
    "sampled",
    "balanced",
    "mix70",
    "varied",
    "late",
    "all_leads",
    "mix10",
    "mix30",
    "mix90",
)
EPOCHS = (0, 1, 2, 4, 8, 16)
SOURCES = ("sense", "uci")
RATES = (5, 6, 4, 3)
DECAYS = ("flat", "linear")


def scaler_forward(self, data, observed_indicator):
    # The upstream scalar torch.tensor(1, device=...) performs a host copy
    # inside forward. The same integer clamp works in a CUDA graph.
    n = observed_indicator.sum(self.dim, keepdim=self.keepdim).clamp_min(1)
    loc = (data * observed_indicator).sum(self.dim, keepdim=self.keepdim) / n
    var = (((data - loc) * observed_indicator) ** 2).sum(self.dim, keepdim=self.keepdim) / n
    scale = torch.sqrt(var + self.minimum_scale)
    return self.transform(data, loc, scale), loc, scale


def graph_scaler(net):
    s = net.backbone.scaler
    v = torch.randn(3, 512, 1)
    mask = torch.ones_like(v, dtype=torch.bool)
    mask[0] = False
    mask[1, :200] = False
    ref = s(v, mask)
    s.forward = scaler_forward.__get__(s)
    torch.testing.assert_close(s(v, mask), ref, atol=0, rtol=0)
    return net


def build(name):
    if name.startswith("bolt_"):
        return network(name.split("_")[1])
    if name in ("linear", "patch"):
        return Quantiles(name).cuda()
    if name == "ttm":
        from safetensors.torch import load_file
        from tsfm_public import TinyTimeMixerConfig, TinyTimeMixerForPrediction

        path = Path(os.environ.get("TTM_ROOT", "/tmp/sense-icml27-ttm/model"))
        net = TinyTimeMixerForPrediction(
            TinyTimeMixerConfig.from_json_file(str(path / "config.json"))
        )
        net.load_state_dict(load_file(path / "model.safetensors"), strict=True)
        return graph_scaler(net).cuda()
    root = Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache/huggingface/hub")))
    assert name in ("c2", "c2_lora")
    from chronos.chronos2 import Chronos2Model

    path = root / "models--amazon--chronos-2/snapshots/29ec3766d36d6f73f0696f85560a422f50e8498c"
    net = Chronos2Model.from_pretrained(str(path), local_files_only=True).cuda()
    if name == "c2_lora":
        from peft import LoraConfig, get_peft_model

        net = get_peft_model(
            net,
            LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=["self_attention." + a for a in ("q", "v", "k", "o")]
                + ["output_patch_embedding.output_layer"],
            ),
        )
        assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 1206912
    q = net.quantiles.cpu().numpy()
    idx = np.abs(q[None, :] - np.arange(1, 10)[:, None] / 10).argmin(1)
    np.testing.assert_allclose(q[idx], np.arange(1, 10) / 10, atol=1.0e-6)
    net.deciles = torch.tensor(idx, device="cuda")
    return net


def predict(net, name, x, y=None):
    if name in ("linear", "patch", "ttm"):
        valid = x.isfinite()
        m = torch.nan_to_num(torch.nanmean(x, 1, keepdim=True))
        centered = torch.where(valid, x - m, 0.0)
        sd = (centered.square().sum(1) / valid.sum(1).clamp(min=1)).sqrt().clamp(min=1.0e-4)
        if name == "ttm":
            v = F.pad(centered, (161, 0)) + m
            mask = F.pad(valid, (161, 0))
            q = net(
                past_values=v[:, :, None], past_observed_mask=mask[:, :, None]
            ).prediction_outputs[:, :63, 0][:, None, :]
            tau = x.new_full((1, 1, 1), 0.5)
            sd = sd.square().add(1e-5).sqrt()
        else:
            t = F.pad(centered / sd[:, None], (1, 0))
            if net.patch:
                t = net.embed(t.unfold(1, 16, 8)) + net.pos
                for block in net.layers:
                    t = block(t)
                t = net.norm(t).flatten(1)
            q = net.head(t).float().view(-1, 9, 63) * sd[:, None, None] + m[:, None]
            tau = torch.arange(1, 10, device=x.device)[None, :, None] / 10
        if y is None:
            return q.float()
        d = (y[:, :63].nan_to_num()[:, None] - q) / sd[:, None, None]
        return 2 * (torch.maximum(tau * d, (tau - 1) * d) * y[:, :63].isfinite()[:, None]).mean()
    if name.startswith("bolt_"):
        if y is None:
            return net(context=x).quantile_preds
        # Identical to the native masked quantile loss without dynamic indexing.
        encoded, ls, embed, mask = net.encode(x)
        pred = net.output_patch_embedding(net.decode(embed, mask, encoded)).view(len(x), 9, 64)
        target = net.instance_norm(y, ls)[0][:, None]
        valid = target.isfinite()
        d = target.nan_to_num() - pred
        loss = 2 * torch.abs(d * ((d <= 0).float() - net.quantiles[None, :, None])) * valid
        return loss.mean(dim=-2).sum(dim=-1).mean()
    o = net(context=x, num_output_patches=4, future_target=y)
    if y is not None:
        return o.loss
    return o.quantile_preds.index_select(1, net.deciles)


def score(net, name, rows):
    # Score the same 48 target readings at leads 16-63 and 1-48.
    x = torch.cat([F.pad(rows[:, :336], (15, 0), value=torch.nan), rows[:, :351]])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        q = predict(net, name, x)
    a, b = q.float().chunk(2, dim=0)
    pred = torch.stack([a[:, :, 15:63], b[:, :, :48]], dim=1).transpose(-1, -2)
    if name == "ttm":
        return (pred[:, :, :, 0] - rows[:, None, -48:]).abs().mean(-1)
    w = WEIGHTS
    center = 2 * w.cumsum(0) - 1 - w
    pred = pred.sort(-1).values
    return (((pred - rows[:, None, -48:, None]).abs() - pred * center) * w).sum(-1).mean(-1)


def splits(src):
    raw, norm, u, g, days = ordered(src)
    late, j, sc, ug, ud = later(src)
    assert days.max() * 48 + 47 < ud.min() * 48 - 351
    bit = np.load(REG / f"register_{src}_tiny_718_issue.npy").astype(int)
    folds, a = assignment(bit, 70)
    _, b = assignment(bit, 50)
    b = {k: assignment(bit, k)[1].ravel() for k in (10, 30, 50, 90)}
    return (
        raw.reshape(-1, 399),
        norm.repeat(2),
        folds,
        a.ravel(),
        b,
        late.reshape(-1, 399)[: len(j)],
        sc,
    )


def masks(folds, i):
    group = np.empty(sum(len(x) for x in folds), int)
    for k, index in enumerate(folds):
        group[index] = k
    test = (group == i).repeat(2)
    val = (group == (i + 1) % 5).repeat(2)
    return ~(test | val), val, test


def training_plan(folds, i, a, b):
    # Every occurrence selects one complete training record per epoch, common order.
    tr, va, te = masks(folds, i)
    ix = np.flatnonzero(tr)
    seed = 840 + i
    ids = np.stack([np.random.default_rng([seed, 310793, k]).permutation(ix) for k in range(16)])
    origin = np.random.default_rng([seed, 51423]).integers(337, size=ids.shape)
    jitter = np.random.default_rng([seed, 12774]).integers(8, size=ids.shape)
    fixed = np.full_like(ids, 336)
    return dict(
        early=fixed,
        sampled=origin,
        all_leads=fixed,
        late=fixed + 15,
        mix10=351 - 15 * b[10][ids],
        mix30=351 - 15 * b[30][ids],
        mix90=351 - 15 * b[90][ids],
        balanced=351 - 15 * b[50][ids],
        mix70=351 - 15 * a[ids],
        varied=351 - (8 * a[ids] + jitter),
    ), ids


def make_train(raw, origins, ids, schedule):
    # Row ends at each origin and the output is always aligned by forecast lead.
    x = raw.index_select(0, ids.flatten())
    pos = origins.reshape(-1, 1)
    hist = pos + torch.arange(-351, 0, device=raw.device)
    ctx = torch.where(hist >= 0, x.gather(1, hist.clamp(min=0)), torch.nan)
    tar = pos + torch.arange(64, device=raw.device)
    begin = pos if schedule in ("sampled", "all_leads") else 351
    ok = (tar >= begin) & (tar < 399) & (tar < pos + 63)
    y = torch.where(ok, x.gather(1, tar.clamp(max=398)), torch.nan)
    assert torch.all(ok.sum(-1) == (63 if schedule in ("sampled", "all_leads") else 48))
    if schedule not in ("sampled", "all_leads"):
        assert torch.equal(y[ok].view(-1, 48), x[:, -48:])
    assert (ctx.isfinite().sum(-1) == pos.flatten()).all()
    return torch.cat([ctx, y], -1).unflatten(0, ids.shape)


class Engine:
    """Reusable CUDA graphs. Reset all parameters and optimisation state between fits."""

    def __init__(self, name, bs=128, ev=128):
        self.name = name
        self.bs = bs
        self.ev = ev
        torch.manual_seed(710249)
        self.net = build(name)
        self.params = [p for p in self.net.parameters() if p.requires_grad]
        self.initial = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.lr = torch.tensor(0.00001, device="cuda")
        self.opt = torch.optim.AdamW(
            self.params, lr=self.lr, weight_decay=0.0, fused=True, capturable=True
        )
        self.x = torch.randn(bs, 415, device="cuda")
        self.x[:, :15] = torch.nan
        self.x[:, 351:366] = torch.nan
        self.x[:, -1] = torch.nan
        self.X = torch.randn(ev, 399, device="cuda")
        self.net.train()
        for _ in range(4):
            assert self.train_step().isfinite().all()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.loss = self.train_step()
        self.graph.replay()
        assert self.loss.isfinite().all() and self.loss[1] > 0
        self.net.eval()
        with torch.no_grad():
            for _ in range(3):
                score(self.net, name, self.X)
            self.eg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.eg):
                self.yp = score(self.net, name, self.X)
            self.eg.replay()
        self.reset(842)
        # Compare eager and replay after a complete reset. The graph must see updated weights.
        self.net.eval()
        with torch.no_grad():
            ref = score(self.net, name, self.X)
            self.eg.replay()
            torch.testing.assert_close(ref, self.yp, rtol=2.0e-4, atol=2.0e-5)
        print(
            "READY",
            name,
            sum(p.numel() for p in self.params),
            torch.cuda.max_memory_reserved() / 1e9,
            flush=True,
        )

    def train_step(self):
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = predict(self.net, self.name, self.x[:, :351], self.x[:, 351:])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        return torch.stack([loss.detach(), norm.detach()])

    def reset(self, seed):
        self.net.load_state_dict(self.initial)
        for state in self.opt.state.values():
            for v in state.values():
                v.zero_()
        torch.manual_seed(seed + 40100)

    @torch.no_grad()
    def evaluate(self, raw, norm):
        self.net.eval()
        out = torch.empty((len(raw), 2), device="cuda")
        for j in range(0, len(raw), self.ev):
            rows = raw[j : j + self.ev]
            self.X[: len(rows)].copy_(rows)
            self.eg.replay()
            out[j : j + len(rows)].copy_(self.yp[: len(rows)])
        return out.cpu().numpy().astype(float) * 100 / norm[:, None]

    def sweep(self, src, data, fold, schedule, decay, path):
        st = time.monotonic()
        raw, norm, folds, a, b, future, fnorm = data
        train, val, test = masks(folds, fold)
        plan, ids = training_plan(folds, fold, a, b)
        assert np.all(train[ids]) and not (train & test).any() and not (val & test).any()
        origins = plan[schedule]
        seed = 840 + fold
        x = torch.tensor(raw, device="cuda", dtype=torch.float32)
        bank = make_train(
            x,
            torch.as_tensor(origins, device="cuda"),
            torch.as_tensor(ids, device="cuda"),
            schedule,
        )
        bs = self.bs
        steps = math.ceil(bank.size(1) / bs)
        pad = steps * bs - bank.size(1)
        if pad:
            # Missing labels give padded rows exactly zero loss.
            r = bank[:, :pad].clone()
            r[:, :, 351:] = torch.nan
            bank = torch.cat((bank, r), dim=1)
        bank = bank.view(16, steps, bs, -1)
        ramp = torch.arange(16 * steps, 0, -1, device="cuda", dtype=torch.float32) / (16 * steps)
        if decay == "flat":
            ramp.fill_(1)
        rates = torch.tensor([10.0 ** (-v) for v in RATES], device="cuda")[:, None] * ramp[None, :]
        self.reset(seed)
        start = self.evaluate(x, norm)
        assert np.isfinite(start).all()
        cr = np.full((len(RATES), len(EPOCHS), len(raw), 2), np.nan)
        cr[:, 0] = start
        best = float("inf")
        choice = None
        log = np.full((len(RATES), 16, 2), np.nan)
        for k, r in enumerate(RATES):
            self.reset(seed)
            h = torch.zeros(16, steps, 2, device="cuda")
            for ep in range(1, 17):
                self.net.train()
                for j in range(steps):
                    self.x.copy_(bank[ep - 1, j])
                    self.lr.copy_(rates[k, (ep - 1) * steps + j])
                    self.graph.replay()
                    h[ep - 1, j].copy_(self.loss)
                if ep not in EPOCHS:
                    continue
                q = self.evaluate(x, norm)
                if not np.isfinite(q).all() or not h[:ep].isfinite().all():
                    print("DIVERGED", src, fold, schedule, decay, r, ep, flush=True)
                    break
                cr[k, EPOCHS.index(ep)] = q
                metric = q[val].mean()
                if metric < best:
                    best = metric
                    choice = (k, EPOCHS.index(ep))
                    if not hasattr(self, "best"):
                        self.best = copy.deepcopy(self.net.state_dict())
                    else:
                        for name, v in self.net.state_dict().items():
                            self.best[name].copy_(v)
            log[k] = h.mean(1).cpu().numpy()
        if choice is None:
            raise ValueError("No stable fit")
        if start[val].mean() <= best and self.name not in ("patch", "linear"):
            choice = (0, 0)
            self.net.load_state_dict(self.initial)
        else:
            self.net.load_state_dict(self.best)
        check = self.evaluate(x, norm)
        np.testing.assert_allclose(check, cr[choice], rtol=1.0e-5, atol=1.0e-5)
        mid = time.monotonic()
        forecast = self.evaluate(torch.tensor(future, dtype=torch.float32, device="cuda"), fnorm)
        assert np.isfinite(forecast).all()
        # Save only scores and fold membership. Keep the 5 held-out groups separate.
        tmp = path.with_suffix(f".{os.getpid()}.partial")
        with tmp.open("wb") as file:
            np.savez(
                file,
                cr=cr.astype("f"),
                future=forecast.astype("f"),
                best=choice,
                epochs=EPOCHS,
                rates=RATES,
                train=train,
                test=test,
                val=val,
                train_log=log,
                steps=steps,
                early=(origins == 336).mean(),
                late=(origins == 351).mean(),
                n_targets=len(raw),
                n_future=len(future),
                src=src,
                model=self.name,
                schedule=schedule,
                decay=decay,
                fold=fold,
            )
        tmp.replace(path)
        print(
            "DONE",
            path.stem,
            "train",
            round(mid - st, 2),
            "eval",
            round(time.monotonic() - mid, 2),
            "rate",
            RATES[choice[0]],
            "ep",
            EPOCHS[choice[1]],
            flush=True,
        )


def jobs(args):
    # The first block includes both fixed origin directions and sampling for each model.
    for decay in DECAYS:
        for sched in SCHEDULES:
            for name in MODELS:
                if (
                    name not in args.models
                    or sched not in args.schedules
                    or decay not in args.decays
                ):
                    continue
                for i in args.folds:
                    for src in args.sources:
                        yield name, src, i, sched, decay


def pathof(name, src, i, sched, decay):
    return OUT / "folds" / f"{name}-{src}-{i}-{sched}-{decay}.npz"


def run(args):
    global WEIGHTS
    assert os.environ.get("CUDA_VISIBLE_DEVICES") in ("0", "1") and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    WEIGHTS = torch.tensor([0.15] + [0.1] * 7 + [0.15], device="cuda")
    datasets = {src: splits(src) for src in args.sources}
    engines = {}
    for job in reversed(list(jobs(args))) if args.reverse else jobs(args):
        path = pathof(*job)
        if path.exists():
            continue
        name, src, i, sched, decay = job
        if name not in engines:
            engines[name] = Engine(name)
        engines[name].sweep(src, datasets[src], i, sched, decay, path)


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--schedules", nargs="+", choices=SCHEDULES, default=list(SCHEDULES))
    ap.add_argument("--decays", nargs="+", choices=DECAYS, default=list(DECAYS))
    ap.add_argument("--folds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    ap.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    ap.add_argument("--reverse", action="store_true")
    args = ap.parse_args()
    (OUT / "folds").mkdir(parents=True, exist_ok=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(args)
    torch.cuda.synchronize()

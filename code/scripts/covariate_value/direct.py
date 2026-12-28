"""Matched training across covariate subsets for Chronos-2 and Chronos-3 Base.
Assignments disconnect a covariate using the model's own attention groups.
No labels are predicted for covariates. Models see identical target batches.
"""

import gc
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from data import OUT, dataset
from pilot import LEVELS, WEIGHTS, clock, save, setup


def masks(d, k, kind):
    # A balanced factorial experiment per site, random order. For incomplete blocks,
    # use a uniformly random subset of the full factorial.
    rng = np.random.default_rng(d["seed"] + 14569)
    train = d["site"][: d["n"]]
    mask = np.zeros((len(train), k), dtype=bool)
    for site in np.unique(train):
        pos = np.flatnonzero(train == site)
        if kind.startswith(("r", "z")):
            # One channel varies in availability. Others are always observed.
            j = 0 if kind.startswith("r") else 1
            q = int(kind[1:]) / 100
            mask[pos] = True
            ranks = rng.permutation(len(pos))
            mask[pos, j] = ranks < math.floor(q * len(pos) + rng.uniform())
        elif kind in ("mask", "mask30", "mask70", "mask90", "mask10"):
            if kind == "mask":
                a = np.concatenate(
                    [rng.permutation(2**k) for _ in range(math.ceil(len(pos) / 2**k))]
                )[: len(pos)]
                mask[pos] = (a[:, None] >> np.arange(k)) & 1
            else:
                p = int(kind[4:]) / 100
                mask[pos] = rng.random((len(pos), k)) < p
        else:
            assert len(kind) == k and set(kind) <= {"0", "1"}
            mask[pos] = np.array(list(kind)) == "1"
    return mask


def getmodel(family):
    if family == "c3":
        from chronos.chronos3 import Chronos3Model

        p = (
            Path.home()
            / ".cache/huggingface/hub/models--amazon--chronos-3-base/snapshots/82143e8cca0640097599f53020829e66423e1f20"
        )
        model = Chronos3Model.from_pretrained(
            str(p), dtype=torch.float32, local_files_only=True
        ).cuda()
        # Adapt the final six encoder blocks and quantile head. All other parameters
        # stay fixed. Model-level experiment, not an official Chronos-3 training recipe.
        model.requires_grad_(False)
        model.encoder.block[-6:].requires_grad_(True)
        model.encoder.final_layer_norm.requires_grad_(True)
        model.output_patch_embedding.requires_grad_(True)
    else:
        from pilot import load2

        model = load2().model
    assert next(model.parameters()).dtype == torch.float32
    return model


def graph_future(
    self, future_covariates, future_covariates_mask, loc_scale, num_output_patches, batch_size
):
    # Avoid a host synchronisation during CUDA graph capture. The inferred mask is exact.
    assert future_covariates_mask is None and future_covariates is not None
    h = num_output_patches * 16
    f, _ = self.instance_norm(future_covariates, loc_scale)
    f = f.to(self.dtype)
    m = (~torch.isnan(f)).to(f.dtype)
    f = torch.where(m > 0, f, 0.0)
    pad = (0, h - f.shape[1])
    v = torch.nn.functional.pad(f, pad).reshape(batch_size, -1, 16)
    m = torch.nn.functional.pad(m, pad).reshape(batch_size, -1, 16)
    t = torch.arange(h, device=f.device, dtype=torch.float32).reshape(1, -1, 16).expand_as(v)
    t = (t / self.chronos_config.time_encoding_scale).to(f.dtype)
    return torch.cat((t, v, m), -1), m


def eval_pass(model, x, ctx, rows, parts, ids, y=None):
    raw = x.flatten(0, 1)
    fc = raw[:, ctx:].clone()
    fc[::rows] = torch.nan
    return model(
        context=raw[:, :ctx],
        group_ids=ids,
        num_output_patches=parts,
        future_covariates=fc,
        future_target=y,
    )


@torch.no_grad()
def verify(model, d, family):
    model.eval()
    b = 6
    raw = torch.as_tensor(d["X"][:b, :3], device="cuda")
    g = torch.arange(b, device="cuda").repeat_interleave(3)
    ctx = d["ctx"]
    npatch = math.ceil((raw.shape[-1] - ctx) / 16)

    def pred(z, grp):
        return eval_pass(model, z, ctx, z.size(1), npatch, grp).quantile_preds[:: z.size(1)].float()

    a = pred(raw, g)
    if family == "c2":
        from types import MethodType

        model._prepare_patched_future = MethodType(graph_future, model)
        torch.testing.assert_close(a, pred(raw, g), atol=0, rtol=0)
    # Changing the unobserved label must not change any prediction.
    z = raw.clone()
    z[:, 0, ctx:] += torch.randn_like(z[:, 0, ctx:]) * 55
    torch.testing.assert_close(a, pred(z, g), atol=0, rtol=0)
    grp = g.clone()
    grp[2::3] += b
    without = pred(raw, grp)
    z[:, 2, :] = 55 * torch.randn_like(z[:, 2, :])
    torch.testing.assert_close(without, pred(z, grp), atol=0, rtol=0)
    physical = pred(raw[:, :2], torch.arange(b, device="cuda").repeat_interleave(2))
    delta = ((physical - without).abs().mean() / physical.abs().mean().clamp(min=1e-4)).item()
    assert delta < 1e-4, delta
    print(
        "Checks passed: no outcome in forecast, absent covariate isolated, relative removal difference",
        delta,
        flush=True,
    )


def learn(model, d, family, channels, mask, epochs, lr, bs, decay=False):
    """Fixed examples with exactly one presentation per epoch. Discard loss on padded rows."""
    ctx = d["ctx"]
    n = d["n"]
    X = torch.from_numpy(d["X"][:n, [0] + list(map(int, channels))]).cuda()
    rows = X.shape[1]
    H = X.shape[-1] - ctx
    patch = math.ceil(H / 16)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    rate = torch.tensor(lr, device="cuda", dtype=torch.float32)
    opt = torch.optim.AdamW(params, lr=rate, weight_decay=0.01, fused=True, capturable=True)
    seed = 12787 + d["seed"]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    template = torch.empty((bs, rows, X.size(-1)), device="cuda")
    idx = torch.arange(bs, device="cuda")[:, None] * rows
    extra = (
        torch.arange(1, rows, device="cuda")[None, :] * (~torch.tensor(mask, device="cuda")).long()
    )
    g = torch.empty(bs, rows, device="cuda", dtype=torch.long)
    g[:, 0] = idx[:, 0]
    target = torch.full((bs, rows, H), torch.nan, device="cuda")
    graph = torch.cuda.CUDAGraph()

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = eval_pass(
                model, template, ctx, rows, patch, g.flatten(), target.flatten(0, 1)
            ).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        return loss

    st = time.monotonic()
    count = 0
    losses = []
    total_steps = epochs * math.ceil(n / bs)
    for _epoch in range(epochs):
        order = rng.permutation(n)
        pad_count = (-n) % bs
        if pad_count:
            order = np.r_[order, order[:pad_count]]
        chunks = torch.tensor(order.reshape(-1, bs), device="cuda")
        for batch, ids in enumerate(chunks):
            if count % 80 == 0:
                clock()
            if decay:
                rate.fill_(lr * (1 - count / total_steps))
            template.copy_(X.index_select(0, ids))
            g[:, 1:].copy_(idx + extra.index_select(0, ids))
            target[:, 0, :] = template[:, 0, ctx:]
            if pad_count and batch == len(chunks) - 1:
                target[-pad_count:, 0, :] = torch.nan
            if count < 4:
                last = step()
            else:
                if count == 4:
                    with torch.cuda.graph(graph):
                        last = step()
                graph.replay()
            if count % 100 == 0 or count + 1 == total_steps:
                val = float(last.detach().item())
                assert np.isfinite(val)
                losses.append(val)
                if count in (0, 100, 500, 1000, 2000) or count + 1 == total_steps:
                    print(
                        "step",
                        count + 1,
                        "of",
                        total_steps,
                        "loss",
                        round(val, 5),
                        "elapsed",
                        round(time.monotonic() - st, 1),
                        flush=True,
                    )
            count += 1
    torch.cuda.synchronize()
    assert count == total_steps and all(
        float(v["step"].item()) == count for v in opt.state.values()
    )
    return np.array(losses)


def arms_for(chars, kind, extras=True):
    if kind.startswith(("r", "z")) and chars == "12":
        return ["12", "1", "2", "13"]
    if kind == "zero" or kind.startswith(("r", "z")) or "mask" in kind or set(kind) == {"1"}:
        combos = [chars] + [chars.replace(a, "") for a in chars] + [""]
        if extras and len(chars) <= 3:
            combos += [chars.replace("2", a) for a in "375"] + [chars.replace("1", a) for a in "45"]
            combos += [c for c in chars]
        return list(dict.fromkeys(combos))
    return ["".join(a for a, flag in zip(chars, kind, strict=True) if flag == "1")]


@torch.no_grad()
def fast_score(model, d, arms, bs=64):
    model.eval()
    ctx = d["ctx"]
    H = d["X"].shape[-1] - ctx
    x = torch.from_numpy(d["X"]).to("cuda")
    lv = torch.tensor(LEVELS, device="cuda", dtype=torch.float32)
    weights = torch.tensor(WEIGHTS, device="cuda", dtype=torch.float32)
    qi = (lv[:, None] - model.quantiles.reshape(-1).float().cuda()).abs().argmin(1)
    assert torch.allclose(model.quantiles.reshape(-1).float().cuda()[qi], lv, atol=1e-5)
    scores = {}
    for width in sorted(set(map(len, arms)), reverse=True):
        clock()
        rows = width + 1
        z = torch.empty(bs, rows, x.size(-1), device="cuda")
        ids = torch.arange(bs, device="cuda").repeat_interleave(rows)
        patches = math.ceil(H / 16)

        def pred(z=z, rows=rows, patches=patches, ids=ids):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = (
                    eval_pass(model, z, ctx, rows, patches, ids)
                    .quantile_preds[::rows, qi, :H]
                    .float()
                )
            err = z[:, 0, None, ctx:] - p
            return ((lv[:, None] * err + (-err).clamp(min=0)).mean(-1) * weights).sum(-1) * 2

        graph = torch.cuda.CUDAGraph()
        z.copy_(x[:bs, :rows])
        for _ in range(3):
            original = pred()
        with torch.cuda.graph(graph):
            val = pred()
        graph.replay()
        torch.testing.assert_close(val, original, atol=1e-4, rtol=1e-4)
        for arm in [a for a in arms if len(a) == width]:
            selected = x.index_select(1, torch.tensor([0] + list(map(int, arm)), device="cuda"))
            out = torch.empty((math.ceil(len(x) / bs), bs), device="cuda")
            for i, chunk in enumerate(selected.split(bs)):
                if i % 50 == 0:
                    clock()
                z[: len(chunk)].copy_(chunk)
                graph.replay()
                out[i].copy_(val)
                if i % 25 == 0:
                    torch.cuda.current_stream().synchronize()
            vals = out.flatten()[: len(x)].cpu().numpy() * 100 / d["scale"]
            assert np.isfinite(vals).all()
            scores["c" + arm] = vals
            print(
                "CRPS",
                arm,
                [round(float(vals[d["fold"] == f].mean()), 5) for f in range(3)],
                flush=True,
            )
        del graph, val
    return scores


def subsample(d, budget):
    if not budget:
        return d
    # Uniform chronological draws within site from the later sample. No score enters the sample.
    idx = np.concatenate(
        [np.flatnonzero(d["fold"] != 2)]
        + [
            p[np.linspace(0, len(p) - 1, min(len(p), budget)).round().astype(int)]
            for j in np.unique(d["site"])
            if len(p := np.flatnonzero((d["fold"] == 2) & (d["site"] == j)))
        ]
    )
    return {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def main(jobs, family):
    setup()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    key = None
    with torch.cuda.stream(stream):
        for job in jobs:
            ds, seed, channels, kind, ep, lr, budget = job.split(":")
            dest = OUT / f"{ds}_{seed}_{family}_direct_{channels}_{kind}_{ep}_{lr}_{budget}.npz"
            if dest.exists():
                continue
            clock()
            start = time.monotonic()
            print(time.strftime("%FT%TZ", time.gmtime()), dest.name, "start", flush=True)
            if (ds, seed, budget) != key:
                key = ds, seed, budget
                d = subsample(dataset(ds, int(seed)), int(budget))
                print("n", np.bincount(d["fold"]), flush=True)
            model = getmodel(family)
            verify(model, d, family)
            if kind != "zero":
                mask = masks(d, len(channels), kind)
                losses = learn(model, d, family, channels, mask, int(ep), float(lr), 32)
            else:
                mask = np.zeros((d["n"], len(channels)), bool)
                losses = np.array([])
            model.eval()
            gc.collect()
            torch.cuda.empty_cache()
            scores = fast_score(model, d, arms_for(channels, kind), bs=48 if family == "c3" else 64)
            save(dest, d, np.full(d["n"], int(ep)), scores, mask=mask, losses=losses)
            print(
                dest.name,
                "done",
                round(time.monotonic() - start, 1),
                "s",
                "peak GB",
                round(torch.cuda.max_memory_reserved() / 1e9, 2),
                flush=True,
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main(sys.argv[1:], "c2")

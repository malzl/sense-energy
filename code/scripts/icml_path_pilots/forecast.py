"""Generate marginal and increment quantiles on the common case lists."""

import argparse
import os
import time

import numpy as np
import torch
from panel import MODELS, RESULT, inputs, sources

QUANTILES = [
    0.005,
    0.01,
    0.02,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    0.98,
    0.99,
    0.995,
]


def masks(h):
    rows = []

    def add(a, b):
        x = np.zeros(h, bool)
        x[a:b] = True
        rows.append(x)

    w = 2
    while w < h:
        for i in np.unique(
            np.linspace(0, h - w, h - 1 if w == 2 else min(32, h - w + 1)).round().astype(int)
        ):
            add(i, i + w)
        w *= 2
    for i in np.unique(np.linspace(2, h, min(h - 1, 16)).round().astype(int)):
        add(0, i)
    lag = 2
    while lag < h:
        for i in np.unique(np.linspace(0, h - 1 - lag, min(16, h - lag)).round().astype(int)):
            x = np.zeros(h, bool)
            x[[i, i + lag]] = True
            rows.append(x)
        lag *= 2
    add(0, h)
    return np.unique(np.stack(rows), axis=0)


def load(name):
    if name == "timestral":
        from timestral import TimestralForecaster

        model = TimestralForecaster.from_pretrained(
            "mistralai/Timestral-209M",
            device="cuda",
            revision="9874d252ab0aae16f7f7c999f98f98d6ad7d8365",
        )
        return model, np.array([0.01] + [i / 20 for i in range(1, 20)] + [0.99])
    from chronos import Chronos2Pipeline, Chronos3Pipeline

    cls = Chronos3Pipeline if name == "base" else Chronos2Pipeline
    pipe = cls.from_pretrained(str(MODELS[name]), device_map="cuda", dtype=torch.bfloat16)
    return pipe.model.eval(), np.asarray(pipe.quantiles)


def runbatch(model, name, x, h, gap, levels, m=None):
    if name == "timestral":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            p = model.forecast(x, prediction_length=h + gap)
            v = torch.stack([p.quantile(float(z))[:, 0] for z in levels], dim=-1)
        return v[:, gap:].float(), None
    n = (gap + h + 15) // 16
    kw = {}
    if m is not None:
        mask = torch.zeros(len(m), n * 16, device=x.device)
        mask[:, gap : gap + h] = torch.as_tensor(m, device=x.device)
        kw["aggregation_mask"] = mask[None].expand(len(x), -1, -1)
    z = model(context=x, num_output_patches=n, **kw)
    return z.quantile_preds[:, :, gap : gap + h].transpose(1, 2).float(), (
        z.aggregate_preds.float() if kw else None
    )


@torch.inference_mode()
def encode(name, model, levels, d, positive):
    H = d["y"].shape[1]
    ctx = d["ctx"]
    gap = d["gap"]
    m = masks(H)
    vals = {}
    idx = [np.argmin(abs(levels - z)) for z in QUANTILES]

    def push(k, x):
        assert torch.isfinite(x).all(), k
        vals.setdefault(k, []).append(x.cpu().numpy())

    for lo in range(0, len(ctx), 32):
        x = torch.tensor(ctx[lo : lo + 32], dtype=torch.float32, device="cuda")
        q, a = runbatch(model, name, x, H, gap, levels, m if name == "base" else None)
        push("q", q.clamp(min=0) if positive else q)
        delta = torch.diff(x, dim=1, prepend=torch.full_like(x[:, :1], torch.nan))
        qd, _ = runbatch(model, name, delta, H, gap, levels)
        push("qd", qd)
        if name == "base":
            push("agg", a[..., idx].clamp(min=0) if positive else a[..., idx])
            inc = m.copy()
            inc[:, 0] = False
            inc[:, 1:] = m[:, 1:] & m[:, :-1]
            inc[~inc.any(1), 1] = True
            _, ad = runbatch(model, name, delta.abs(), H, gap, levels, inc)
            push("inc", ad[:, :, 1, idx].clamp(min=0))
    record = {k: np.concatenate(v) for k, v in vals.items()}
    if name == "base":
        record["agg_levels"] = levels[idx]
    return dict(
        levels=levels,
        masks=m,
        **record,
        **{k: v for k, v in d.items() if k not in ["ctx", "j", "trust"]},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["base", "chronos2", "timestral"])
    parser.add_argument("--tasks", nargs="+", default=sources())
    opt = parser.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    torch.set_num_threads(1)
    torch.manual_seed(729)
    t = time.monotonic()
    for name in opt.models:
        model, levels = load(name)
        for key in opt.tasks:
            folder = RESULT / name
            folder.mkdir(exist_ok=True, parents=True)
            out = folder / (key + ".npz")
            if out.exists():
                continue
            d = inputs(key)
            z = encode(name, model, levels, d, key == "sense")
            temp = out.with_suffix(".partial.npz")
            np.savez(temp, **z)
            temp.replace(out)
            print(
                name,
                key,
                len(z["q"]),
                round(time.monotonic() - t, 1),
                round(torch.cuda.max_memory_allocated() / 1e9, 2),
                flush=True,
            )
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

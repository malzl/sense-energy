"""Generate paths' input quantiles and direct functional forecasts. Never read test values."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from paired import KEYS, OUT, PILOT, blocks, daily_lead, grid, load_data

sys.path.insert(0, str(PILOT))


def start_model(engine):
    if engine == "timesfm":
        from timesfm3 import TimesFM3Forecaster

        checkpoint = (
            Path.home()
            / ".cache/huggingface/hub/models--google--timesfm-3.0-pytorch/snapshots/297aa8f81ab7e152fa70c00de64e2da596d50572"
        )
        model = TimesFM3Forecaster.from_pretrained(
            str(checkpoint), device="cuda", per_core_batch_size=16, local_files_only=True
        )
        return model, np.array(model.config.quantiles)
    from forecast import load

    return load(engine)


def forward(model, engine, lev, history, h):
    """History dimensions are batch x channel x time. Targets in one row are grouped."""
    b, c, _ = history.shape
    if engine == "timesfm":
        q = np.stack(
            [
                a.quantiles
                for a in model.predict_batch(list(history), horizon=h, return_quantiles=True)
            ]
        )
    elif engine == "timestral":
        x = torch.tensor(history, device="cuda", dtype=torch.float32)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            p = model.forecast(x, prediction_length=h)
            q = torch.stack([p.quantile(float(z)) for z in lev], -1).float().cpu().numpy()
    else:
        x = torch.tensor(history, device="cuda", dtype=torch.float32)
        ids = torch.arange(b, device=x.device).repeat_interleave(c) if c > 1 else None
        a = model(context=x.flatten(0, 1), num_output_patches=(h + 15) // 16, group_ids=ids)
        q = a.quantile_preds[:, :, :h].transpose(1, 2).reshape(b, c, h, -1).float().cpu().numpy()
    assert q.shape == (b, c, h, len(lev)) and np.isfinite(q).all(), (engine, q.shape, history.shape)
    return q


def block_forecasts(model, engine, lev, ctx, h, gap, tau):
    a, n = blocks(ctx, h, gap, tau)
    lead = daily_lead(h, gap)
    # Single-channel and grouped queries receive identical past daily values.
    z = np.full((2, len(a), 4, len(lev)), np.nan, dtype="float32")
    for lo in range(0, len(a), 64):
        pos = np.arange(lo, min(lo + 64, len(a)))
        pos = pos[n[pos] > 0]
        if len(pos) == 0:
            continue
        x = a[pos]
        u = forward(model, engine, lev, x[:, :4].reshape(-1, 1, x.shape[-1]), lead)[:, :, -1]
        z[0, pos] = u.reshape(len(x), 4, -1)
        z[1, pos] = forward(model, engine, lev, x, lead)[:, :4, -1]
    z[:, :, 1] = np.maximum(z[:, :, 1], 0)
    z[:, :, 2] = np.round(z[:, :, 2].clip(0, 1) * h) / h
    z[:, :, 3] = np.round(z[:, :, 3].clip(1 / h, 1 + 1 / h) * h) / h
    return {"block": z[0], "block_group": z[1], "days": n, "daily_lead": lead}


def chrono_native(model, lev, x, delta, hit, h, gap, tau):
    """Native aggregate queries. Group only information from the same series and issue."""
    length = 16 * ((h + gap + 15) // 16)

    def ask(context, mask):
        b, c, t = context.shape
        idx = torch.arange(b, device="cuda").repeat_interleave(c) if c > 1 else None
        return model(
            context=context.reshape(b * c, t),
            group_ids=idx,
            num_output_patches=length // 16,
            aggregation_mask=mask[None].expand(b * c, -1, -1),
        )

    v = torch.arange(length, device="cuda")
    mask = (
        (v[None, :] >= gap) & (v[None, :] < gap + torch.arange(1, h + 1, device="cuda")[:, None])
    ).float()
    a = ask(x[:, None], mask)
    q = a.quantile_preds[:, :, gap : gap + h].transpose(1, 2).float().cpu().numpy()
    peak = a.aggregate_preds[:, :, 1].float().cpu().numpy()
    # Full marginal CDF from all knots, with flat interpolated tails.
    prefix = np.mean(grid(peak, lev, 128) > tau[:, None, None], axis=-1).astype("float32")
    rampmask = mask[-1:].clone()
    rampmask[:, gap] = 0
    both = torch.cat([rampmask, mask[-1:]])
    z = ask(torch.cat([delta.abs(), hit], 0)[:, None], both).aggregate_preds.float()
    u, w = z.chunk(2)
    group = ask(torch.stack([x, delta.abs()], 1), rampmask).aggregate_preds.float()[1::2]
    g = ask(torch.stack([x, hit], 1), mask[-1:]).aggregate_preds.float()[1::2]
    ramp = torch.stack([u[:, 0, 1], group[:, 0, 1]]).clamp(min=0).cpu().numpy()
    count = torch.round(torch.stack([w[:, 1, 0], g[:, 0, 0]]).clamp(min=0, max=h)).cpu().numpy() / h
    return {
        "q": q,
        "peak": peak[:, -1],
        "prefix": prefix,
        "ramp": ramp[0],
        "ramp_group": ramp[1],
        "duration": count[0],
        "duration_group": count[1],
    }


@torch.inference_mode()
def run(model, engine, lev, key):
    dest = OUT / engine / (key + ".npz")
    if dest.exists():
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    data = load_data(key)
    ctx = data["ctx"].astype("float32")
    gap, h = int(data["gap"]), int(data["horizon"])
    tau = data["threshold"]
    result = block_forecasts(model, engine, lev, ctx, h, gap, tau)
    acc = {}
    step = 16 if ctx.shape[1] > 3500 else 32
    if engine == "timestral":
        step = step // 2
    for i in range(0, len(ctx), step):
        s = slice(i, i + step)
        c = ctx[s]
        diff = np.diff(c, axis=1, prepend=np.full_like(c[:, :1], np.nan))
        if engine == "base":
            x = torch.tensor(c, dtype=torch.float32, device="cuda")
            change = torch.tensor(diff, dtype=torch.float32, device="cuda")
            hit = (
                (x > torch.tensor(tau[s], device="cuda")[:, None])
                .float()
                .masked_fill(~x.isfinite(), torch.nan)
            )
            z = chrono_native(model, lev, x, change, hit, h, gap, tau[s])
            z["qd"] = forward(model, engine, lev, diff[:, None], h + gap)[:, 0, gap:]
        else:
            q, qd = np.split(
                forward(model, engine, lev, np.concatenate([c, diff])[:, None], h + gap)[
                    :, 0, gap:
                ],
                2,
            )
            z = dict(q=q, qd=qd)
        for k, r in z.items():
            assert np.isfinite(r).all(), (key, k)
            acc.setdefault(k, []).append(r)
    result.update({k: np.concatenate(v) for k, v in acc.items()})
    if key.startswith("sense"):
        for k in ["q", "peak"]:
            if k in result:
                result[k] = result[k].clip(min=0)
        for k in ["block", "block_group"]:
            result[k][:, 0] = result[k][:, 0].clip(min=0)
    temp = dest.with_suffix(".partial.npz")
    np.savez(temp, ids=data["ids"], lev=lev, threshold=tau, **result)
    temp.replace(dest)
    print(
        key,
        len(ctx),
        "days min/median",
        result["days"].min(),
        np.median(result["days"]),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["base", "timesfm", "timestral"])
    parser.add_argument("--keys", nargs="+", default=KEYS)
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.manual_seed(9581)
    t = time.monotonic()
    model, lev = start_model(args.model)
    print(args.model, len(lev))
    for k in args.keys:
        run(model, args.model, lev, k)
        print(
            k,
            round(time.monotonic() - t, 1),
            round(torch.cuda.max_memory_allocated() / 1e9, 2),
            flush=True,
        )


if __name__ == "__main__":
    main()

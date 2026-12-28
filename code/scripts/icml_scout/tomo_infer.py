"""Per-step quantiles and aggregate (sum, max, min) quantiles over many windows, one forward pass.

    CUDA_VISIBLE_DEVICES=0 /home/malzn/fm-envs/chronos3/bin/python code/scripts/icml_scout/tomo_infer.py \
        --family base --context 8192 --set test

Reads the v2 hospital panel and its lead-1 cases (target = the 48 half-hours of the next local day,
issued at 16:30; the forecast horizon is 63 steps, the target day is steps 15..62). For every case the
model is called once with a stack of aggregation masks inside the target day; the output holds the
103 per-step quantiles of the 48 target steps and the quantiles of the sum, max and min over every
mask. Chunks are resumable. Nothing here uses the target readings.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "results/experiments/hospital_forecast_v2"
OUT = ROOT / "results/experiments/icml_scout/tomography"
HUB = Path.home() / ".cache/huggingface/hub"
SNAP = {
    "large": "models--amazon--chronos-3-large/snapshots/7145d9f8c5e26d06b13dd03a26cb3276e22be9f6",
    "base": "models--amazon--chronos-3-base/snapshots/82143e8cca0640097599f53020829e66423e1f20",
}
OFFSET, DAY, PATCH = 15, 48, 16
# quantile levels kept for the aggregates (indices into the model's 103 levels are resolved at run time)
AGG_LEVELS = [
    0.005,
    0.01,
    0.02,
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    0.98,
    0.99,
    0.995,
]


def mask_family(day=DAY):
    """Masks over the target day: contiguous windows and lagged pairs. Returns (K, day) bool and a frame."""
    rows, meta = [], []
    for length, stride in ((2, 1), (4, 1), (8, 2), (16, 4), (24, 6), (48, 1)):
        for s in range(0, day - length + 1, stride):
            m = np.zeros(day, bool)
            m[s : s + length] = True
            rows.append(m)
            meta.append(("window", length, s, 0))
    for lag in (2, 4, 8, 16, 24):
        for s in range(0, day - lag, 2):
            m = np.zeros(day, bool)
            m[[s, s + lag]] = True
            rows.append(m)
            meta.append(("pair", 2, s, lag))
    # held-out masks: never used for reconstruction, only to test it
    rng = np.random.default_rng(7)
    for length in (3, 6, 12, 32):
        for s in rng.choice(day - length + 1, size=6, replace=False):
            m = np.zeros(day, bool)
            m[s : s + length] = True
            rows.append(m)
            meta.append(("held_window", length, int(s), 0))
    for size in (3, 6, 12):
        for _ in range(8):
            m = np.zeros(day, bool)
            m[rng.choice(day, size=size, replace=False)] = True
            rows.append(m)
            meta.append(("held_scatter", size, -1, 0))
    return np.stack(rows), pd.DataFrame(meta, columns=["kind", "size", "start", "lag"])


def cases_for(case_set, every):
    if case_set == "test":
        c = pd.read_parquet(V2 / "cases/d01.parquet")
        c = c[c.split.eq("test") & c.eligible]
    else:
        c = pd.read_parquet(V2 / "inputs/confirm.parquet")
        c = c[c.lead.eq(1) & c.eligible]
    days = np.sort(c.day.unique())[::every]
    return c[c.day.isin(days)].reset_index(drop=True)


def trust_cases(cases):
    """One case per trust (two or more sites) and day on which every site of the trust is eligible with a complete
    target day. ``j`` then indexes the trust; the member sites are in ``members``."""
    roster = pd.read_csv(V2 / "roster.csv")
    size = roster.groupby("trust").j.size()
    trusts = sorted(size[size >= 2].index)
    c = cases.merge(roster[["j", "trust"]], on="j")
    rows = []
    for (trust, day), g in c.groupby(["trust", "day"]):
        if trust in trusts and len(g) == size[trust] and g.observed.eq(48).all():
            rows.append(
                dict(
                    day=day,
                    trust=trust,
                    j=trusts.index(trust),
                    first=int(g["first"].iloc[0]),
                    last=int(g["last"].iloc[0]),
                    members=sorted(g.j.tolist()),
                )
            )
    return pd.DataFrame(rows).sort_values(["day", "j"]).reset_index(drop=True), trusts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--family", default="base")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--set", default="test")
    p.add_argument("--every", type=int, default=1, help="keep every n-th day")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--level", default="site", choices=["site", "trust"])
    args = p.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from chronos import Chronos3Pipeline

    torch.set_num_threads(4)
    name = f"{args.family}_c{args.context}_{args.set}" + ("" if args.level == "site" else "_trust")
    dest = OUT / "cache" / name
    dest.mkdir(parents=True, exist_ok=True)
    cases = cases_for(args.set, args.every)
    masks, meta = mask_family()
    meta.to_csv(dest / "masks.csv", index=False)
    np.save(dest / "masks.npy", masks)
    with np.load(V2 / "panel.npz") as f:
        hist, y = f["hist"], f["y"]
    start_of = np.argmax(np.isfinite(y), axis=0)
    if args.level == "trust":
        # the trust series is the sum of its sites' history; it starts when its last site starts
        cases, trusts = trust_cases(cases)
        roster = pd.read_csv(V2 / "roster.csv")
        members = [roster.j[roster.trust.eq(t)].to_numpy() for t in trusts]
        hist = np.stack([hist[:, m].sum(1) for m in members], axis=1)
        start_of = np.array([start_of[m].max() for m in members])
    cases.to_parquet(dest / "cases.parquet")

    pipe = Chronos3Pipeline.from_pretrained(
        str(HUB / SNAP[args.family]), device_map="cuda", dtype=torch.bfloat16
    )
    model = pipe.model
    levels = np.array(pipe.quantiles)
    keep = [int(np.argmin(np.abs(levels - q))) for q in AGG_LEVELS]
    assert np.allclose(levels[keep], AGG_LEVELS)
    np.save(dest / "levels.npy", levels)
    np.save(dest / "agg_levels.npy", levels[keep])
    n_out = (OFFSET + DAY + PATCH - 1) // PATCH
    full = np.zeros((len(masks), n_out * PATCH), np.float32)
    full[:, OFFSET : OFFSET + DAY] = masks
    full = torch.from_numpy(full).cuda()

    chunk, t0, done = 1024, time.monotonic(), 0
    for lo in range(0, len(cases), chunk):
        path = dest / f"part_{lo:06d}.npz"
        if path.exists():
            continue
        hi = min(lo + chunk, len(cases))
        q_all, a_all = [], []
        for b in range(lo, hi, args.batch):
            e = min(b + args.batch, hi)
            ctx = np.full((e - b, args.context), np.nan, np.float32)
            for r, i in enumerate(range(b, e)):
                last, j = int(cases["last"].iloc[i]), int(cases.j.iloc[i])
                begin = max(last - args.context + 1, start_of[j])
                seg = hist[begin : last + 1, j]
                ctx[r, args.context - len(seg) :] = seg
            with torch.inference_mode():
                out = model(
                    context=torch.from_numpy(ctx).cuda(),
                    num_output_patches=n_out,
                    aggregation_mask=full[None].expand(e - b, -1, -1),
                )
            q = out.quantile_preds[:, :, OFFSET : OFFSET + DAY].float().clamp(min=0)  # (B, Q, 48)
            a = out.aggregate_preds[..., keep].float().clamp(min=0)  # (B, K, 3, 25)
            q_all.append(q.permute(0, 2, 1).cpu().numpy().astype(np.float32))
            a_all.append(a.cpu().numpy().astype(np.float32))
        np.savez(path, q=np.concatenate(q_all), agg=np.concatenate(a_all))
        done += hi - lo
        print(f"{name}: {hi}/{len(cases)} ({done / (time.monotonic() - t0):.1f}/s)", flush=True)
    print("complete", flush=True)


if __name__ == "__main__":
    main()

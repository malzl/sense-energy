# ruff: noqa: PD011
"""Path forecasts on public fev-bench tasks from one frozen model, scored with the six fps-bench losses.

    CUDA_VISIBLE_DEVICES=0 /home/malzn/fm-envs/chronos3/bin/python code/scripts/icml_scout/pub_paths.py

Stage 2 of the public pilot (stage 1: pub_data.py). For every item and window the model is called twice: on the
context (per-step quantiles plus the quantiles of the sum, max and min over a family of step masks, one forward
pass) and on the first-differenced context (per-step quantiles of the increments, needed by the AskTwice baseline).

All couplings reorder the SAME stratified draws of the per-step margins (32 members, as in fps-bench), so the
per-step distributions are identical across methods:

  independent, comonotone
  baron        Gaussian AR(1) copula, parameter = lag-one autocorrelation of the raw context (Baron et al. 2025)
  asktwice     lag-one correlation per step from the widths of the level and the increment forecasts, Student-t (8)
               copula sampler (after AskTwice, 2612.23306; the paper's value-to-latent calibration step is omitted,
               so this is an approximation of that method)
  implied_ar   Gaussian AR(1) copula whose parameter is chosen per forecast to match the aggregate forecasts
  tomo         particles started at implied_ar and moved to match the aggregate forecasts; margins exact
  recon        as tomo, but the per-step margins are answers like any other and are reconciled too (every answer
               weighted equally); recon_diff adds the increment forecasts

Losses (fps-bench, PathFM 2610.22358): energy score, energy score of increments, variogram score of order 0.5, CRPS of
the horizon sum and maximum (all scaled by the seasonal error), CRPS of the first-passage time above the threshold.
Items with a non-finite truth, threshold or seasonal error are left out of every loss (a simplification of the
official scorer, which masks steps).
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tomo_paths import ar1_scores, crps_samples, reorder  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/icml_scout/public"
HUB = Path.home() / ".cache/huggingface/hub"
SNAP = {
    "large": "models--amazon--chronos-3-large/snapshots/7145d9f8c5e26d06b13dd03a26cb3276e22be9f6",
    "base": "models--amazon--chronos-3-base/snapshots/82143e8cca0640097599f53020829e66423e1f20",
}
DEV = "cuda"
N = 32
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
GRID = [0.0, 0.3, 0.5, 0.65, 0.75, 0.82, 0.88, 0.92, 0.95, 0.97, 0.985, 0.995]


def mask_family(h):
    """Step masks over a horizon of h steps: sliding windows at dyadic lengths, prefixes, and lagged pairs."""
    rows = []
    length = 2
    while length < h:
        starts = np.unique(np.linspace(0, h - length, min(h - length + 1, 32)).round().astype(int))
        for s in starts:
            m = np.zeros(h, bool)
            m[s : s + length] = True
            rows.append(m)
        length *= 2
    for t in np.unique(
        np.linspace(2, h, min(h - 1, 16)).round().astype(int)
    ):  # prefixes: running sum / maximum
        m = np.zeros(h, bool)
        m[:t] = True
        rows.append(m)
    lag = 2
    while lag < h:
        starts = np.unique(np.linspace(0, h - lag - 1, min(h - lag, 16)).round().astype(int))
        for s in starts:
            m = np.zeros(h, bool)
            m[[s, s + lag]] = True
            rows.append(m)
        lag *= 2
    full = np.ones(h, bool)
    rows.append(full)
    return np.unique(np.stack(rows), axis=0)


class Aggregator:
    def __init__(self, masks):
        self.m = torch.as_tensor(masks, dtype=torch.float32, device=DEV)
        self.neg = (self.m - 1) * 1e9

    def __call__(self, x):
        s = x @ self.m.T
        big = (x[:, :, None, :] + self.neg).amax(-1)
        small = (x[:, :, None, :] - self.neg).amin(-1)
        return torch.stack([s, big, small], dim=-1)


def draws(q, levels, n):
    """Stratified draws (B, n, H) from piecewise-linear quantile functions q (B, H, L), sorted along n."""
    u = (torch.arange(n, device=DEV) + 0.5) / n
    idx = torch.clamp(torch.searchsorted(levels, u) - 1, 0, len(levels) - 2)
    w = torch.clamp((u - levels[idx]) / (levels[idx + 1] - levels[idx]), 0, 1)
    return (q[..., idx] + (q[..., idx + 1] - q[..., idx]) * w).permute(0, 2, 1)


def mismatch(x, target, aggregator, weight):
    f = aggregator(x).sort(dim=1).values  # noqa: PD011
    return (((f - target) ** 2) * weight).mean(dim=(1, 2, 3))


def fit(
    z,
    init,
    target,
    aggregator,
    weight,
    steps,
    diff_target=None,
    last=None,
    lr=0.03,
    margin_weight=1.0,
    exact=True,
):
    """Particles moved to match the aggregate laws (and, optionally, the increment laws).

    ``exact``: the result is the margin draws reordered by the particles' ranks (per-step margins untouched).
    Otherwise the particles themselves are returned: the per-step margins are then one more set of answers,
    reconciled with the aggregate answers (``margin_weight`` = steps / (3 x masks) weights every answer equally)."""
    x = init.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = mismatch(x, target, aggregator, weight).sum()
        loss = loss + margin_weight * ((x.sort(dim=1).values - z) ** 2).mean(dim=(1, 2)).sum()  # noqa: PD011
        if diff_target is not None:
            inc = torch.diff(x, dim=2, prepend=last[:, None, None].expand(-1, x.shape[1], 1))
            loss = (
                loss
                + margin_weight
                * ((inc.sort(dim=1).values - diff_target) ** 2).mean(dim=(1, 2)).sum()
            )  # noqa: PD011
        loss.backward()
        opt.step()
    return reorder(z, x.detach()) if exact else x.detach()


def energy(x, y):
    """Energy score of x (B, N, D) against y (B, D), plain Euclidean norm (fps-bench convention)."""
    n = x.shape[1]
    return (x - y[:, None]).norm(dim=-1).mean(1) - torch.cdist(x, x).sum(dim=(1, 2)) / (2 * n * n)


def losses(x, y, se, tau):
    """The six fps-bench losses per item: x (B, N, H) and y (B, H) in original units."""
    xs, ys = x / se[:, None, None], y / se[:, None]
    es = energy(xs, ys)
    des = energy(
        torch.diff(xs, dim=2, prepend=torch.zeros_like(xs[:, :, :1])),
        torch.diff(ys, dim=1, prepend=torch.zeros_like(ys[:, :1])),
    )
    h = x.shape[2]
    t_idx, s_idx = torch.triu_indices(h, h, offset=1, device=x.device)
    vs = torch.zeros(len(x), device=x.device)
    for c in range(0, len(t_idx), 4096):
        t, s = t_idx[c : c + 4096], s_idx[c : c + 4096]
        model = (xs[:, :, t] - xs[:, :, s]).abs().sqrt().mean(1)
        vs += ((ys[:, t] - ys[:, s]).abs().sqrt() - model).square().sum(1)
    vs = vs / max(len(t_idx), 1)
    cum = crps_samples(xs.sum(-1), ys.sum(-1))
    mx = crps_samples(xs.amax(-1), ys.amax(-1))

    def fpt(v, thr):
        ex = v > thr
        first = ex.float().argmax(-1) + 1
        return torch.where(ex.any(-1), first, torch.full_like(first, h + 1)).float()

    fp = crps_samples(fpt(x, tau[:, None, None]), fpt(y, tau[:, None]))
    return dict(es=es, des=des, vs05=vs, cumsum_crps=cum, max_crps=mx, fpt_crps=fp)


def width(q, levels):
    """AskTwice width of quantile forecasts q (B, H, L): mean over p of (Q(p) - Q(1-p)) / (2 z_p)."""
    out = 0
    nd = torch.distributions.Normal(0.0, 1.0)
    for p in (0.75, 0.9, 0.95):
        hi = int(torch.argmin((levels - p).abs()))
        lo = int(torch.argmin((levels - (1 - p)).abs()))
        out = out + (q[..., hi] - q[..., lo]) / (2 * nd.icdf(torch.tensor(p)))
    return out / 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--family", default="base")
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument(
        "--max-items", type=int, default=256, help="items x windows scored per task (evenly spaced)"
    )
    p.add_argument("--steps", type=int, default=200)
    args = p.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    from chronos import Chronos3Pipeline

    torch.set_num_threads(4)
    torch.manual_seed(0)
    pipe = Chronos3Pipeline.from_pretrained(
        str(HUB / SNAP[args.family]), device_map="cuda", dtype=torch.bfloat16
    )
    model = pipe.model
    levels = torch.tensor(pipe.quantiles, device=DEV, dtype=torch.float32)
    keep = [int(torch.argmin((levels - a).abs())) for a in AGG_LEVELS]
    al = levels[keep]
    files = sorted(
        (OUT / "data").glob("*.npz"), key=lambda f: (int(np.load(f)["horizon"]), f.name)
    )  # short first
    if args.tasks:
        files = [f for f in files if f.stem in {t.replace("/", "__") for t in args.tasks}]
    dest = OUT / f"scores_{args.family}"
    dest.mkdir(parents=True, exist_ok=True)
    for file in files:
        out_file = dest / f"{file.stem}.csv"
        if out_file.exists():
            continue
        d = np.load(file)
        h = int(d["horizon"])
        ok = (
            np.isfinite(d["y"]).all(1)
            & np.isfinite(d["tau"])
            & np.isfinite(d["se"])
            & (d["se"] > 0)
        )
        ok &= np.isfinite(d["ctx"][:, -1])  # the increment query needs the last observed value
        idx = np.flatnonzero(ok)
        if len(idx) > args.max_items:
            idx = idx[np.linspace(0, len(idx) - 1, args.max_items).round().astype(int)]
        masks = mask_family(h)
        aggregator = Aggregator(masks)
        size = aggregator.m.sum(1)
        weight = torch.stack([1 / size**2, torch.ones_like(size), torch.ones_like(size)], dim=-1)[
            None, None
        ]
        n_out = math.ceil(h / 16)
        full = torch.zeros(len(masks), n_out * 16, device=DEV)
        full[:, :h] = aggregator.m
        batch = int(max(2, min(64, 1.2e9 // (N * len(masks) * h * 4 * 8))))
        rows, t0 = [], time.monotonic()
        for lo in range(0, len(idx), batch):
            ii = idx[lo : lo + batch]
            b = len(ii)
            ctx = torch.as_tensor(d["ctx"][ii], device=DEV)
            y = torch.as_tensor(d["y"][ii], device=DEV, dtype=torch.float32)
            se = torch.as_tensor(d["se"][ii], device=DEV, dtype=torch.float32)
            tau = torch.as_tensor(d["tau"][ii], device=DEV, dtype=torch.float32)
            with torch.inference_mode():
                o = model(
                    context=ctx,
                    num_output_patches=n_out,
                    aggregation_mask=full[None].expand(b, -1, -1),
                )
                q = o.quantile_preds[:, :, :h].float().permute(0, 2, 1)  # (B, H, L)
                agg = o.aggregate_preds[..., keep].float()  # (B, K, 3, 25)
                dctx = torch.diff(ctx, dim=1, prepend=torch.full_like(ctx[:, :1], float("nan")))
                qd = (
                    model(context=dctx, num_output_patches=n_out)
                    .quantile_preds[:, :, :h]
                    .float()
                    .permute(0, 2, 1)
                )
            q, agg, qd = q.clone(), agg.clone(), qd.clone()
            # work in units of a per-item scale so that one learning rate fits every series
            sc = torch.nanmean(ctx.abs(), dim=1).clamp(min=1e-6)
            z = draws(q, levels, N) / sc[:, None, None]
            u = (torch.arange(N, device=DEV) + 0.5) / N
            pos = torch.clamp(torch.searchsorted(al, u) - 1, 0, len(al) - 2)
            wgt = torch.clamp((u - al[pos]) / (al[pos + 1] - al[pos]), 0, 1)
            a = agg / sc[:, None, None, None]
            target = (a[..., pos] + (a[..., pos + 1] - a[..., pos]) * wgt).permute(
                0, 3, 1, 2
            )  # (B, N, K, 3)
            zd = draws(qd, levels, N) / sc[:, None, None]  # increments, sorted along N
            last = ctx[:, -1] / sc
            eps = torch.randn(b, N, h, device=DEV)

            paths = {"independent": reorder(z, torch.rand(b, N, h, device=DEV)), "comonotone": z}
            c0 = torch.nan_to_num(ctx - torch.nanmean(ctx, dim=1, keepdim=True))
            valid = (torch.isfinite(ctx[:, 1:]) & torch.isfinite(ctx[:, :-1])).float()
            rho_b = (
                (c0[:, 1:] * c0[:, :-1] * valid).sum(1) / (c0**2).sum(1).clamp(min=1e-12)
            ).clamp(-0.99, 0.999)
            paths["baron"] = reorder(z, ar1_scores(eps, rho_b))
            s_w, d_w = width(q, levels), width(qd, levels)
            mx = torch.stack([s_w[:, 1:], s_w[:, :-1], d_w[:, 1:]]).amax(0).clamp(min=1e-12)
            s1, s0, dd = s_w[:, 1:] / mx, s_w[:, :-1] / mx, d_w[:, 1:] / mx
            rho_h = ((s0**2 + s1**2 - dd**2) / (2 * s0 * s1 + 1e-9)).clamp(-0.99, 0.999)  # (B, H-1)
            g = [eps[:, :, 0]]
            for t in range(1, h):
                r = rho_h[:, t - 1 : t]
                g.append(r * g[-1] + torch.sqrt(1 - r**2) * eps[:, :, t])
            chi = torch.distributions.Chi2(torch.tensor(8.0)).sample((b, N)).to(DEV) / 8
            paths["asktwice"] = reorder(z, torch.stack(g, dim=2) / chi.sqrt()[:, :, None])

            best = torch.full((b,), float("inf"), device=DEV)
            rho = torch.zeros(b, device=DEV)
            for r in GRID:
                loss = mismatch(reorder(z, ar1_scores(eps, r)), target, aggregator, weight)
                better = loss < best
                best, rho = (
                    torch.where(better, loss, best),
                    torch.where(better, torch.full_like(rho, r), rho),
                )
            paths["implied_ar"] = reorder(z, ar1_scores(eps, rho))
            paths["tomo"] = fit(z, paths["implied_ar"], target, aggregator, weight, args.steps)
            mw = h / (3 * len(masks))
            paths["recon"] = fit(
                z,
                paths["implied_ar"],
                target,
                aggregator,
                weight,
                args.steps,
                margin_weight=mw,
                exact=False,
            )
            paths["recon_diff"] = fit(
                z,
                paths["implied_ar"],
                target,
                aggregator,
                weight,
                args.steps,
                zd,
                last,
                margin_weight=mw,
                exact=False,
            )
            for name, xp in paths.items():
                ls = losses(xp * sc[:, None, None], y, se, tau)
                rec = {"item": ii, "window": d["window"][ii], "method": name}
                rec.update({k: v.double().cpu().numpy() for k, v in ls.items()})
                rows.append(pd.DataFrame(rec))
        df = pd.concat(rows, ignore_index=True)
        df.to_csv(out_file, index=False)
        task_mean = (
            df.groupby(["method", "window"])
            .mean(numeric_only=True)
            .drop(columns="item")
            .groupby("method")
            .mean()
        )
        print(
            f"{file.stem}: {len(idx)} items, H={h}, K={len(masks)}, {time.monotonic() - t0:.0f}s",
            flush=True,
        )
        print(task_mean.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()

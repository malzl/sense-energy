"""A decision made from the paths: the day-ahead import ceiling of a peak-shaving battery.

    CUDA_VISIBLE_DEVICES=0 /home/malzn/fm-envs/chronos3/bin/python code/scripts/icml_scout/tomo_decision.py --limit 6000

Battery: power 20% of the site's mean half-hourly import, energy for two hours at that power, full at midnight, no
recharge during the day. The operator fixes one import ceiling c for the next day at 16:30. During the day the
battery discharges whenever import exceeds c (up to its power and remaining energy); that controller needs no
forecast. A ceiling that is too low empties the battery before the peak; one that is too high leaves energy unused.

Each path ensemble chooses the ceiling that minimises the mean simulated peak over its 64 scenarios. The realised
peak reduction follows from running the same controller on the metered day. ``capture`` is the realised reduction
as a share of the reduction with perfect foresight of the day (the best ceiling in hindsight).

Ensembles: the same couplings as elsewhere (independent, comonotone, schaake, schaake_recal, implied_ar, tomo),
``recon`` (margins reconciled with the aggregate forecasts), and two references without scenarios: ``median``
(ceiling = best ceiling for the per-step median forecast) and ``oracle`` (best ceiling in hindsight, capture 1).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tomo_lib import OUT, V2, load, margin_draws  # noqa: E402
from tomo_paths import (  # noqa: E402
    DEV,
    Aggregator,
    ar1_scores,
    head_quantile_fn,
    mismatch,
    pit,
    quantile_crps_t,
    reorder,
)
from tomo_variants import SCALES, fit_particles, rescale  # noqa: E402

GRID = [0.0, 0.5, 0.75, 0.88, 0.92, 0.95, 0.97, 0.985, 0.995]
CAP, HOURS = 0.2, 2.0


def run_day(x, c, cap=CAP, energy=CAP * 2 * HOURS):
    """Peak after the threshold controller: x (..., 48) load, c (...) ceiling broadcastable to x[..., 0]."""
    left = torch.full_like(c + x[..., 0], energy)
    peak = torch.full_like(left, -1e9)
    for t in range(x.shape[-1]):
        d = torch.minimum(
            torch.minimum((x[..., t] - c).clamp(min=0), torch.full_like(left, cap)), left
        )
        left = left - d
        peak = torch.maximum(peak, x[..., t] - d)
    return peak


def choose(paths, n_grid=64):
    """Ceiling minimising the mean simulated peak over the scenarios: paths (B, N, 48) -> (B,)."""
    hi = paths.amax(dim=(1, 2))
    lo = (paths.amax(-1).amin(1) - CAP).clamp(min=0)
    grid = (
        lo[:, None] + (hi - lo)[:, None] * torch.linspace(0, 1, n_grid, device=paths.device)[None]
    )  # (B, G)
    sim = run_day(paths[:, :, None, :], grid[:, None, :])  # (B, N, G)
    return torch.gather(grid, 1, sim.mean(1).argmin(1, keepdim=True))[:, 0]


def best_ceiling(y):
    """Lowest attainable peak of a known day (power and energy limits): y (B, 48)."""
    s = y.sort(dim=-1, descending=True).values  # noqa: PD011
    k = torch.arange(1, y.shape[-1] + 1, device=y.device)
    return torch.maximum(s[:, 0] - CAP, ((s.cumsum(-1) - CAP * 2 * HOURS) / k).amax(-1)).clamp(
        min=0
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="base_c8192_test")
    p.add_argument("--limit", type=int, default=6000)
    p.add_argument("--batch", type=int, default=96)
    args = p.parse_args()
    torch.manual_seed(0)
    D = load(args.name)
    cases, q, agg, obs = D["cases"], D["q"], D["agg"], D["obs"]
    roster = pd.read_csv(V2 / "roster.csv").set_index("j")
    scale = cases.j.map(roster.scale_kwh).to_numpy().astype(np.float32)
    meta = D["meta"]
    fit_k = np.flatnonzero(~meta.kind.str.startswith("held").to_numpy())
    aggregator = Aggregator(D["masks"][fit_k])
    size = aggregator.m.sum(1)
    weight = torch.stack([1 / size**2, torch.ones_like(size), torch.ones_like(size)], dim=-1)[
        None, None
    ]
    mw = 48 / (3 * len(fit_k))
    lv = torch.as_tensor(D["levels"], device=DEV, dtype=torch.float32)
    n = 64
    u = pit(q, D["levels"], obs)
    complete = np.isfinite(obs).all(1)
    day, j = cases.day.to_numpy(), cases.j.to_numpy()
    qs = torch.as_tensor(q, device=DEV)
    ob = torch.as_tensor(np.nan_to_num(obs), device=DEV)
    med = qs[:, :, 51:52]
    crps_by_scale = (
        torch.stack(
            [
                torch.where(
                    torch.as_tensor(np.isfinite(obs), device=DEV),
                    quantile_crps_t((med + s * (qs - med)).clamp(min=0), ob, lv),
                    torch.nan,
                ).nanmean(1)
                for s in SCALES
            ],
            1,
        )
        .cpu()
        .numpy()
    )
    s_hist = np.ones(len(cases), np.float32)
    donors_of = {}
    for site in np.unique(j):
        idx = np.flatnonzero((j == site) & complete)
        idx = idx[np.argsort(day[idx])]
        csum = np.cumsum(crps_by_scale[idx], axis=0)
        for pos, i in enumerate(idx):
            if pos >= n:
                donors_of[i] = idx[:pos]
                s_hist[i] = SCALES[int(np.argmin(csum[pos - 1]))]
    scored = np.array(sorted(donors_of))
    scored = scored[:: max(1, len(scored) // args.limit)]
    print(f"{len(scored)} site-days", flush=True)

    rows, t0 = [], time.monotonic()
    for lo in range(0, len(scored), args.batch):
        idx = scored[lo : lo + args.batch]
        b = len(idx)
        sc = torch.as_tensor(scale[idx], device=DEV)
        z = (
            torch.as_tensor(margin_draws(q[idx], D["levels"], n), device=DEV, dtype=torch.float32)
            / sc[:, None, None]
        )
        y = torch.as_tensor(obs[idx], device=DEV, dtype=torch.float32) / sc[:, None]
        a = torch.as_tensor(agg[idx][:, fit_k], device=DEV) / sc[:, None, None, None]
        target = head_quantile_fn(a, D["agg_levels"], n)
        eps = torch.randn(b, n, 48, device=DEV)
        tmpl = torch.as_tensor(
            np.stack([u[donors_of[i][-n:]] for i in idx]), device=DEV, dtype=torch.float32
        )
        tmpl = tmpl + 1e-6 * torch.rand_like(tmpl)
        paths = {
            "independent": reorder(z, torch.rand(b, n, 48, device=DEV)),
            "comonotone": z,
            "schaake": reorder(z, tmpl),
            "schaake_recal": reorder(rescale(z, s_hist[idx]), tmpl),
        }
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
        paths["tomo"] = reorder(
            z, fit_particles(z, paths["implied_ar"], target, aggregator, weight)
        )
        paths["recon"] = fit_particles(
            z, paths["implied_ar"], target, aggregator, weight, margin_weight=mw
        ).clamp(min=0)

        peak0 = y.amax(1)
        perfect = peak0 - best_ceiling(y)
        ceilings = {name: choose(x) for name, x in paths.items()}
        ceilings["median"] = best_ceiling(
            torch.as_tensor(q[idx][:, :, 51], device=DEV) / sc[:, None]
        )
        ceilings["oracle"] = best_ceiling(y)
        for name, c in ceilings.items():
            got = peak0 - run_day(y, c)
            rows.append(
                pd.DataFrame(
                    {
                        "case": idx,
                        "method": name,
                        "reduction": got.cpu().numpy(),
                        "perfect": perfect.cpu().numpy(),
                        "peak": peak0.cpu().numpy(),
                        "ceiling": c.cpu().numpy(),
                    }
                )
            )
        if (lo // args.batch) % 10 == 0:
            print(f"{lo + b}/{len(scored)} ({time.monotonic() - t0:.0f}s)", flush=True)
    out = pd.concat(rows, ignore_index=True)
    out["j"], out["day"] = out.case.map(cases.j), out.case.map(cases.day)
    out.to_parquet(OUT / f"decision_{args.name}.parquet")
    g = out.groupby("method")
    tab = pd.DataFrame(
        {
            "capture_pooled_%": 100 * g.reduction.sum() / g.perfect.sum(),
            "reduction_%_of_peak": 100 * g.reduction.sum() / g.peak.sum(),
        }
    )
    site = out.groupby(["method", "j"])[["reduction", "perfect"]].sum()
    tab["capture_site_mean_%"] = (100 * site.reduction / site.perfect).groupby("method").mean()
    print(tab.sort_values("capture_pooled_%").round(2).to_string())
    # paired block bootstrap of the pooled capture difference against schaake (14-day blocks)
    wide_r = out.pivot(index="case", columns="method", values="reduction")
    perf = out[out.method == "oracle"].set_index("case").perfect
    days = out[out.method == "oracle"].set_index("case").day
    block = ((days - days.min()) / np.timedelta64(14, "D")).astype(int).to_numpy()
    ids = np.unique(block)
    rng = np.random.default_rng(3)
    for a_, b_ in (
        ("recon", "schaake"),
        ("recon", "schaake_recal"),
        ("recon", "median"),
        ("tomo", "schaake"),
        ("recon", "comonotone"),
    ):
        est = 100 * (wide_r[a_].sum() - wide_r[b_].sum()) / perf.sum()
        draws = []
        for _ in range(1999):
            pick = np.concatenate([np.flatnonzero(block == i) for i in rng.choice(ids, len(ids))])
            draws.append(
                100
                * (wide_r[a_].to_numpy()[pick].sum() - wide_r[b_].to_numpy()[pick].sum())
                / perf.to_numpy()[pick].sum()
            )
        lo_, hi_ = np.quantile(draws, [0.025, 0.975])
        print(f"capture {a_} minus {b_}: {est:+.2f} points ({lo_:+.2f} to {hi_:+.2f})")


if __name__ == "__main__":
    main()

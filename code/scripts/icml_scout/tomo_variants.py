"""Should the per-step margins be kept fixed, or reconciled with the aggregate forecasts as well?

    CUDA_VISIBLE_DEVICES=0 /home/malzn/fm-envs/chronos3/bin/python code/scripts/icml_scout/tomo_variants.py --limit 3000

The per-step intervals of the model over-cover (84% for a nominal 80%), while its aggregate forecasts are calibrated
at every window size. Reordering fixed margins therefore cannot reproduce the aggregate forecasts exactly. Variants:

  schaake            fixed margins, ranks of the site's last 64 forecast-error days
  schaake_recal      as schaake, margins rescaled around the median by the factor that minimised the per-step score on
                     the site's EARLIER days (history-based recalibration)
  tomo               fixed margins, reconstruction from the aggregate forecasts (as in tomo_paths.py)
  tomo_scale         one spread factor per forecast, chosen together with the dependence parameter to match the
                     aggregate forecasts; then reconstruction with the rescaled margins (no history used)
  recon              particles matched to the aggregate forecasts; the per-step margins are answers like any other
                     (every answer weighted equally), so they are reconciled too

Scores add the per-step CRPS and the coverage of the per-step 80% interval of the resulting ensemble.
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
    crps_samples,
    energy_variogram,
    head_quantile_fn,
    mismatch,
    path_functionals,
    pit,
    quantile_crps_t,
    reorder,
)

GRID = [0.0, 0.5, 0.75, 0.88, 0.92, 0.95, 0.97, 0.985, 0.995]
SCALES = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1]


def rescale(z, s):
    """Spread of margin draws z (B, N, T) around each step's median multiplied by s (B,) or scalar."""
    med = z.median(dim=1, keepdim=True).values  # noqa: PD011
    s = torch.as_tensor(s, device=z.device, dtype=z.dtype).reshape(-1, 1, 1)
    return (med + s * (z - med)).clamp(min=0)


def fit_particles(z, init, target, aggregator, weight, steps=300, lr=0.03, margin_weight=1.0):
    x = init.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = mismatch(x, target, aggregator, weight).sum()
        loss = loss + margin_weight * ((x.sort(dim=1).values - z) ** 2).mean(dim=(1, 2)).sum()  # noqa: PD011
        loss.backward()
        opt.step()
    return x.detach()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="base_c8192_test")
    p.add_argument("--limit", type=int, default=3000)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--scale-variant", action="store_true")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    torch.manual_seed(0)
    D = load(args.name)
    cases, q, agg, obs = D["cases"], D["q"], D["agg"], D["obs"]
    roster = pd.read_csv(V2 / "roster.csv").set_index("j")
    scale = cases.j.map(roster.scale_kwh).to_numpy().astype(np.float32)
    meta = D["meta"]
    fit_k = np.flatnonzero(~meta.kind.str.startswith("held").to_numpy())
    day_k = int(np.flatnonzero((meta.kind == "window") & (meta["size"] == 48))[0])
    aggregator = Aggregator(D["masks"][fit_k])
    size = aggregator.m.sum(1)
    weight = torch.stack([1 / size**2, torch.ones_like(size), torch.ones_like(size)], dim=-1)[
        None, None
    ]
    al = torch.as_tensor(D["agg_levels"], device=DEV, dtype=torch.float32)
    lv = torch.as_tensor(D["levels"], device=DEV, dtype=torch.float32)
    n = 64
    u = pit(q, D["levels"], obs)
    complete = np.isfinite(obs).all(1)
    day, j = cases.day.to_numpy(), cases.j.to_numpy()

    # history-based recalibration factor: per site, the factor with the lowest mean per-step CRPS on earlier days
    t0 = time.monotonic()
    qs = torch.as_tensor(q, device=DEV)
    ob = torch.as_tensor(np.nan_to_num(obs), device=DEV)
    med = qs[:, :, 51:52]
    crps_by_scale = []
    for s in SCALES:
        c = quantile_crps_t((med + s * (qs - med)).clamp(min=0), ob, lv)  # (cases, 48)
        crps_by_scale.append(
            torch.where(torch.as_tensor(np.isfinite(obs), device=DEV), c, torch.nan).nanmean(1)
        )
    crps_by_scale = torch.stack(crps_by_scale, 1).cpu().numpy()  # (cases, scales)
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
    print(
        f"{len(scored)} cases; setup {time.monotonic() - t0:.0f}s; history factor quantiles",
        np.quantile(s_hist[scored], [0.1, 0.5, 0.9]).round(2),
        flush=True,
    )

    rows = []
    for lo in range(0, len(scored), args.batch):
        idx = scored[lo : lo + args.batch]
        b = len(idx)
        sc = torch.as_tensor(scale[idx], device=DEV)
        z = (
            torch.as_tensor(margin_draws(q[idx], D["levels"], n), device=DEV, dtype=torch.float32)
            / sc[:, None, None]
        )
        y = torch.as_tensor(obs[idx], device=DEV, dtype=torch.float32) / sc[:, None]
        a_all = torch.as_tensor(agg[idx], device=DEV) / sc[:, None, None, None]
        target = head_quantile_fn(a_all[:, fit_k], D["agg_levels"], n)
        eps = torch.randn(b, n, 48, device=DEV)
        tmpl = torch.as_tensor(
            np.stack([u[donors_of[i][-n:]] for i in idx]), device=DEV, dtype=torch.float32
        )
        tmpl = tmpl + 1e-6 * torch.rand_like(tmpl)

        paths = {"schaake": reorder(z, tmpl)}
        z_hist = rescale(z, s_hist[idx])
        paths["schaake_recal"] = reorder(z_hist, tmpl)
        # dependence parameter alone (fixed margins), and jointly with a spread factor
        best = torch.full((b,), float("inf"), device=DEV)
        best_fixed = best.clone()
        rho_fixed, rho_s, s_imp = (
            torch.zeros(b, device=DEV),
            torch.zeros(b, device=DEV),
            torch.ones(b, device=DEV),
        )
        for s in SCALES:
            zs = rescale(z, s)
            for rho in GRID:
                loss = mismatch(reorder(zs, ar1_scores(eps, rho)), target, aggregator, weight)
                better = loss < best
                best = torch.where(better, loss, best)
                rho_s = torch.where(better, torch.full_like(rho_s, rho), rho_s)
                s_imp = torch.where(better, torch.full_like(s_imp, s), s_imp)
                if s == 1.0:
                    bf = loss < best_fixed
                    best_fixed = torch.where(bf, loss, best_fixed)
                    rho_fixed = torch.where(bf, torch.full_like(rho_fixed, rho), rho_fixed)
        x = fit_particles(z, reorder(z, ar1_scores(eps, rho_fixed)), target, aggregator, weight)
        paths["tomo"] = reorder(z, x)
        if args.scale_variant:
            zs = rescale(z, s_imp)
            x = fit_particles(zs, reorder(zs, ar1_scores(eps, rho_s)), target, aggregator, weight)
            paths["tomo_scale"] = reorder(zs, x)
        # every answer (48 per-step margins, 3 aggregates on each mask) weighted equally
        mw = 48 / (3 * len(fit_k))
        x = fit_particles(
            z, reorder(z, ar1_scores(eps, rho_fixed)), target, aggregator, weight, margin_weight=mw
        )
        paths["recon"] = x.clamp(min=0)

        cap = torch.full((b,), 0.2, device=DEV)
        theta = torch.as_tensor(q[idx][:, :, 51].max(1), device=DEV, dtype=torch.float32) / sc
        fy = path_functionals(y[:, None], cap, theta)
        truth_day = torch.stack([y.sum(1), y.amax(1), y.amin(1)], dim=-1)

        def base_rec(name):
            return {"case": idx, "method": name}  # noqa: B023

        rec = base_rec("head")
        cd = quantile_crps_t(a_all[:, day_k], truth_day, al)
        for k, nm in enumerate(("energy_q", "peak_q", "trough_q")):
            rec[nm] = cd[:, k].cpu().numpy()
        qo = torch.as_tensor(q[idx], device=DEV) / sc[:, None, None]
        rec["step_crps"] = quantile_crps_t(qo, y, lv).mean(1).cpu().numpy()
        rec["cov80"] = ((y >= qo[:, :, 11]) & (y <= qo[:, :, 91])).float().mean(1).cpu().numpy()
        rows.append(pd.DataFrame(rec))
        for name, xp in paths.items():
            rec = base_rec(name)
            f = path_functionals(xp, cap, theta)
            es, vs = energy_variogram(xp, y)
            rec["energy_score"], rec["variogram"] = es.cpu().numpy(), vs.cpu().numpy()
            for k, v in f.items():
                rec[k] = crps_samples(v, fy[k][:, 0]).cpu().numpy()
            day_s = torch.stack([xp.sum(-1), xp.amax(-1), xp.amin(-1)], dim=-1)
            cd = quantile_crps_t(torch.quantile(day_s, al, dim=1).permute(1, 2, 0), truth_day, al)
            for k, nm in enumerate(("energy_q", "peak_q", "trough_q")):
                rec[nm] = cd[:, k].cpu().numpy()
            rec["step_crps"] = (
                crps_samples(xp.permute(0, 2, 1).reshape(-1, xp.shape[1]), y.reshape(-1))
                .reshape(b, 48)
                .mean(1)
                .cpu()
                .numpy()
            )
            lo80, hi80 = torch.quantile(xp, 0.1, dim=1), torch.quantile(xp, 0.9, dim=1)
            rec["cov80"] = ((y >= lo80) & (y <= hi80)).float().mean(1).cpu().numpy()
            rec["fit_loss"] = mismatch(xp, target, aggregator, weight).cpu().numpy()
            rows.append(pd.DataFrame(rec))
        rows.append(
            pd.DataFrame(
                {
                    "case": idx,
                    "method": "_par",
                    "s_implied": s_imp.cpu().numpy(),
                    "s_hist": s_hist[idx],
                    "rho_s": rho_s.cpu().numpy(),
                }
            )
        )
        if (lo // args.batch) % 5 == 0:
            print(f"{lo + b}/{len(scored)} ({time.monotonic() - t0:.0f}s)", flush=True)
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(OUT / f"scores_variants_{args.name}{args.tag}.parquet")
    par = out[out.method == "_par"]
    print(
        "implied spread factor:",
        par.s_implied.value_counts(normalize=True).sort_index().round(2).to_dict(),
    )
    print(
        "history spread factor:",
        par.s_hist.value_counts(normalize=True).sort_index().round(2).to_dict(),
    )
    s = out[out.method != "_par"].copy()
    s["j"] = s.case.map(cases.j)
    cols = [
        "step_crps",
        "cov80",
        "energy_score",
        "variogram",
        "peak_q",
        "energy_q",
        "trough_q",
        "peak",
        "shaved",
        "ramp",
        "range",
        "broad",
        "excess",
        "peak4h",
        "fit_loss",
    ]
    lev = s.groupby(["method", "j"])[cols].mean().groupby("method").mean()
    pd.set_option("display.width", 250)
    print((lev * 100).round(2).T.to_string())


if __name__ == "__main__":
    main()

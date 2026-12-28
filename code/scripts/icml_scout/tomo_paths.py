"""Build path ensembles from the same margins by several couplings, and score functionals of the paths.

    CUDA_VISIBLE_DEVICES=0 /home/malzn/fm-envs/chronos3/bin/python code/scripts/icml_scout/tomo_paths.py \
        --name base_c8192_test

Every method reorders the SAME stratified draws of each step's forecast margin, so all methods share the
per-step distributions exactly; only the dependence differs.

Couplings
  independent   a fresh random permutation per step
  comonotone    equal ranks at all steps
  schaake       ranks of the site's own probability-integral-transform (PIT) paths on its most recent
                complete days before the target day (Schaake shuffle on forecast errors), one member per day
  gauss_hist    Gaussian copula with the correlation of the site's past PIT paths (expanding, shrunk)
  implied_ar    Gaussian AR(1) copula whose single parameter is chosen, per forecast, to match the model's
                own aggregate forecasts (sum, max, min over windows): no history of errors needed
  tomo          particles started at ``implied_ar`` (or another coupling) and moved so that the laws of the
                sum, max and min over the queried masks match the aggregate forecasts; final paths are the
                margin draws reordered by the particles' ranks

The target readings enter only the PITs of EARLIER days (schaake, gauss_hist) and the scores.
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

DEV = "cuda"
NDTR = torch.distributions.Normal(0.0, 1.0)


def pit(q, levels, obs):
    """PIT of obs (n, 48) under piecewise-linear quantile functions q (n, 48, L), clipped to the outer levels."""
    n, t, _ = q.shape
    u = np.full((n, t), np.nan, np.float32)
    for i in range(n):
        for s in range(t):
            if np.isfinite(obs[i, s]):
                u[i, s] = np.interp(obs[i, s], q[i, s], levels)
    return u


def reorder(z, score):
    """Reorder margin draws z (B, N, T), sorted along N, by the ranks of score (B, N, T) along N."""
    ranks = score.argsort(dim=1).argsort(dim=1)
    return torch.gather(z, 1, ranks)


def ar1_scores(eps, rho):
    """Gaussian AR(1) scores from innovations eps (B, N, T) with parameter rho (B,) or scalar."""
    rho = torch.as_tensor(rho, device=eps.device, dtype=eps.dtype).reshape(-1, 1)
    out = [eps[:, :, 0]]
    c = torch.sqrt(1 - rho**2)
    for t in range(1, eps.shape[2]):
        out.append(rho * out[-1] + c * eps[:, :, t])
    return torch.stack(out, dim=2)


class Aggregator:
    """Sum, max and min of paths over a fixed set of masks, on the GPU."""

    def __init__(self, masks):
        self.m = torch.as_tensor(masks, dtype=torch.float32, device=DEV)  # (K, T)
        self.neg = (self.m - 1) * 1e9

    def __call__(self, x):
        """x (B, N, T) -> (B, N, K, 3)"""
        s = x @ self.m.T
        big = (x[:, :, None, :] + self.neg).amax(-1)
        small = (x[:, :, None, :] - self.neg).amin(-1)
        return torch.stack([s, big, small], dim=-1)


def head_quantile_fn(agg, agg_levels, n):
    """The aggregate forecasts (B, K, 3, L) read at the n plotting positions (i + 0.5) / n: (B, n, K, 3)."""
    u = (torch.arange(n, device=DEV) + 0.5) / n
    lv = torch.as_tensor(agg_levels, device=DEV, dtype=torch.float32)
    idx = torch.clamp(torch.searchsorted(lv, u) - 1, 0, len(lv) - 2)
    w = torch.clamp((u - lv[idx]) / (lv[idx + 1] - lv[idx]), 0, 1)
    lo, hi = agg[..., idx], agg[..., idx + 1]
    return (lo + (hi - lo) * w).permute(0, 3, 1, 2)


def mismatch(x, target, aggregator, weight):
    """Mean squared distance between the sorted aggregates of the paths and the aggregate forecasts: (B,)."""
    f = aggregator(x).sort(dim=1).values  # (B, N, K, 3)  # noqa: PD011
    return (((f - target) ** 2) * weight).mean(dim=(1, 2, 3))


def implied_ar(z, eps, target, aggregator, weight, grid):
    """Per case, the AR(1) parameter on ``grid`` whose reordered paths best match the aggregate forecasts."""
    best = torch.full((len(z),), float("inf"), device=DEV)
    arg = torch.zeros(len(z), device=DEV)
    for rho in grid:
        x = reorder(z, ar1_scores(eps, rho))
        loss = mismatch(x, target, aggregator, weight)
        better = loss < best
        best, arg = (
            torch.where(better, loss, best),
            torch.where(better, torch.full_like(arg, rho), arg),
        )
    return arg, best


def tomography(z, init, target, aggregator, weight, steps=300, lr=0.03, margin_weight=1.0):
    """Move particles from ``init`` (B, N, T) to match the aggregate forecasts, keeping each step's sorted
    particles close to the margin draws z; return the margin draws reordered by the particles' ranks."""
    x = init.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = mismatch(x, target, aggregator, weight).sum()
        loss = loss + margin_weight * ((x.sort(dim=1).values - z) ** 2).mean(dim=(1, 2)).sum()  # noqa: PD011
        loss.backward()
        opt.step()
    with torch.no_grad():
        final = reorder(z, x.detach())
        return final, mismatch(final, target, aggregator, weight)


def path_functionals(x, cap, theta):
    """Scalar functionals of paths x (B, N, T) in units of the site scale. cap (B,): discharge power limit;
    theta (B,): a level. Returns a dict of (B, N) arrays."""
    d = x[:, :, 1:] - x[:, :, :-1]
    out = {
        "peak": x.amax(-1),
        "energy": x.sum(-1),
        "trough": x.amin(-1),
        "ramp": d.abs().amax(-1),
        "range": x.amax(-1) - x.amin(-1),
        "peak4h": x.unfold(-1, 8, 1).mean(-1).amax(-1),
        "excess": (x - theta[:, None, None]).clamp(min=0).sum(-1),
        "tpeak": x.argmax(-1).float(),
    }
    # lowest attainable peak with discharge power <= cap and energy <= 4 * cap (two hours at full power)
    s = x.sort(dim=-1, descending=True).values  # noqa: PD011
    k = torch.arange(1, x.shape[-1] + 1, device=x.device)
    budget = (s.cumsum(-1) - 4 * cap[:, None, None]) / k
    out["shaved"] = torch.maximum(s[:, :, 0] - cap[:, None], budget.amax(-1)).clamp(min=0)
    # half-hours above 90% of the path's own peak: how broad the peak is
    out["broad"] = (x >= 0.9 * x.amax(-1, keepdim=True)).float().sum(-1)
    return out


def crps_samples(s, y):
    """Empirical CRPS of samples s (B, N) against y (B,)."""
    s = s.sort(dim=1).values  # noqa: PD011
    n = s.shape[1]
    k = torch.arange(n, device=s.device)
    return (s - y[:, None]).abs().mean(1) - ((2 * k - n + 1) * s).sum(1) / n**2


def energy_variogram(x, y):
    """Energy score (norm / sqrt(T)) and variogram score of order 0.5 (all lags) of paths x against y."""
    t = x.shape[2]
    es = ((x - y[:, None]) ** 2).sum(-1).div(t).sqrt().mean(1) - 0.5 * torch.cdist(x, x).div(
        t**0.5
    ).mean(dim=(1, 2))
    vx = (x[:, :, :, None] - x[:, :, None, :]).abs().sqrt().mean(1)
    vy = (y[:, :, None] - y[:, None, :]).abs().sqrt()
    return es, ((vy - vx) ** 2).sum(dim=(1, 2)) / (t * (t - 1))


def quantile_crps_t(pred, obs, levels):
    """CRPS from quantiles pred (..., L) at levels against obs (...), tails held constant (torch)."""
    d = obs[..., None] - pred
    pin = torch.where(d >= 0, levels * d, (levels - 1) * d)
    inner = torch.trapezoid(pin, levels, dim=-1)
    return 2 * (inner + pin[..., 0] * levels[0] + pin[..., -1] * (1 - levels[-1]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="base_c8192_test")
    p.add_argument("--members", type=int, default=64)
    p.add_argument("--donors", type=int, default=64)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    torch.manual_seed(0)
    D = load(args.name)
    cases, q, agg, obs = D["cases"], D["q"], D["agg"], D["obs"]
    roster = pd.read_csv(V2 / "roster.csv").set_index("j")
    scale = cases.j.map(roster.scale_kwh).to_numpy().astype(np.float32)
    meta = D["meta"]
    held = meta.kind.str.startswith("held").to_numpy()
    fit_k, held_k = np.flatnonzero(~held), np.flatnonzero(held)
    aggregator, held_agg = Aggregator(D["masks"][fit_k]), Aggregator(D["masks"][held_k])
    # the full-day mask: its sum, max and min are the daily energy, peak and trough
    day_k = int(np.flatnonzero((meta.kind == "window") & (meta["size"] == 48))[0])
    al = torch.as_tensor(D["agg_levels"], device=DEV, dtype=torch.float32)
    n, m = args.members, args.donors
    assert n == m, "all couplings are scored with the same number of members"

    t0 = time.monotonic()
    u = pit(q, D["levels"], obs)
    print(f"PIT done {time.monotonic() - t0:.0f}s", flush=True)
    complete = np.isfinite(obs).all(1)
    day = cases.day.to_numpy()
    j = cases.j.to_numpy()
    donors_of = {}
    for s in np.unique(j):
        idx = np.flatnonzero((j == s) & complete)
        idx = idx[np.argsort(day[idx])]
        for pos, i in enumerate(idx):
            if pos >= m:
                donors_of[i] = idx[:pos]
    scored = np.array(sorted(donors_of))
    if args.limit:
        scored = scored[:: max(1, len(scored) // args.limit)]
    print(f"{len(scored)} scored cases of {len(cases)}", flush=True)

    grid = [0.0, 0.3, 0.5, 0.65, 0.75, 0.82, 0.88, 0.92, 0.95, 0.97, 0.985, 0.995]
    eye = torch.eye(48, device=DEV)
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
        a_all = torch.as_tensor(agg[idx], device=DEV) / sc[:, None, None, None]  # (B, K_all, 3, L)
        target = head_quantile_fn(a_all[:, fit_k], D["agg_levels"], n)  # (B, n, K, 3)
        size = aggregator.m.sum(
            1
        )  # sums are compared per step of the mask so that long windows do not dominate
        weight = torch.stack([1 / size**2, torch.ones_like(size), torch.ones_like(size)], dim=-1)[
            None, None
        ]
        eps = torch.randn(b, n, 48, device=DEV)

        paths = {}
        paths["independent"] = reorder(z, torch.rand(b, n, 48, device=DEV))
        paths["comonotone"] = z
        tmpl = torch.as_tensor(
            np.stack([u[donors_of[i][-m:]] for i in idx]), device=DEV, dtype=torch.float32
        )
        paths["schaake"] = reorder(
            z, tmpl + 1e-6 * torch.rand_like(tmpl)
        )  # jitter breaks ties of clipped PITs
        chols, rho_hist = [], []
        for i in idx:
            zz = NDTR.icdf(torch.as_tensor(u[donors_of[i]], device=DEV).clamp(1e-3, 1 - 1e-3))
            c = torch.corrcoef(zz.T)
            lam = min(1.0, 48 / (2 * len(zz)))
            chols.append(torch.linalg.cholesky((1 - lam) * c + lam * eye + 1e-4 * eye))
            zc = zz - zz.mean(0)
            rho_hist.append(
                ((zc[:, 1:] * zc[:, :-1]).sum() / (zc**2).sum() * 48 / 47).clamp(0, 0.999)
            )
        paths["gauss_hist"] = reorder(z, eps @ torch.stack(chols).transpose(1, 2))
        rho_hist = torch.stack(rho_hist)
        paths["hist_ar"] = reorder(z, ar1_scores(eps, rho_hist))
        rho, _ = implied_ar(z, eps, target, aggregator, weight, grid)
        paths["implied_ar"] = reorder(z, ar1_scores(eps, rho))
        for start in ("implied_ar", "schaake"):
            paths[f"tomo_{start}"], _ = tomography(
                z, paths[start], target, aggregator, weight, steps=args.steps
            )
        # fixed-parameter AR(1) copulas on the whole grid: a history-tuned copula is chosen from these afterwards,
        # per site, on the scores of earlier days only
        for r in grid:
            paths[f"ar_{r}"] = reorder(z, ar1_scores(eps, r))

        cap = torch.full((b,), 0.2, device=DEV)  # 20% of the site's mean half-hourly import
        theta = (
            torch.as_tensor(q[idx][:, :, 51].max(1), device=DEV, dtype=torch.float32) / sc
        )  # peak of the median profile
        fy = path_functionals(y[:, None], cap, theta)
        truth_day = torch.stack([y.sum(1), y.amax(1), y.amin(1)], dim=-1)  # (B, 3)
        truth_held = held_agg(y[:, None])[:, 0]  # (B, K_held, 3)
        held_size = held_agg.m.sum(1)
        norm = torch.stack(
            [held_size, torch.ones_like(held_size), torch.ones_like(held_size)], dim=-1
        )

        def record(name, day_q, held_q, extra):
            """day_q (B, 3, L): quantiles of the daily sum, max, min; held_q (B, K_held, 3, L)."""
            cd = quantile_crps_t(day_q, truth_day, al)  # noqa: B023
            ch = (quantile_crps_t(held_q, truth_held, al) / norm).mean(1)  # noqa: B023
            rec = {"case": idx, "method": name}  # noqa: B023
            for k, nm in enumerate(("energy_q", "peak_q", "trough_q")):
                rec[nm] = cd[:, k].cpu().numpy()
            for k, nm in enumerate(("held_sum", "held_max", "held_min")):
                rec[nm] = ch[:, k].cpu().numpy()
            rec.update(extra)
            rows.append(pd.DataFrame(rec))

        record("head", a_all[:, day_k], a_all[:, held_k], {})
        for name, x in paths.items():
            f = path_functionals(x, cap, theta)
            es, vs = energy_variogram(x, y)
            extra = {"energy_score": es.cpu().numpy(), "variogram": vs.cpu().numpy()}
            extra["fit_loss"] = mismatch(x, target, aggregator, weight).cpu().numpy()
            for k, v in f.items():
                extra[k] = crps_samples(v, fy[k][:, 0]).cpu().numpy()
            day_s = torch.stack([x.sum(-1), x.amax(-1), x.amin(-1)], dim=-1)  # (B, n, 3)
            day_q = torch.quantile(day_s, al, dim=1).permute(1, 2, 0)
            held_q = torch.quantile(held_agg(x), al, dim=1).permute(1, 2, 3, 0)
            record(name, day_q, held_q, extra)
        rows.append(
            pd.DataFrame(
                {
                    "case": idx,
                    "method": "_rho",
                    "implied": rho.cpu().numpy(),
                    "hist": rho_hist.cpu().numpy(),
                }
            )
        )
        if (lo // args.batch) % 10 == 0:
            print(f"{lo + b}/{len(scored)} ({time.monotonic() - t0:.0f}s)", flush=True)
    out = pd.concat(rows, ignore_index=True)
    dest = OUT / f"scores_{args.name}{args.tag}.parquet"
    out.to_parquet(dest)
    print("written", dest, flush=True)
    s = (
        out[out.method != "_rho"]
        .groupby("method")
        .mean(numeric_only=True)
        .drop(columns=["case", "implied", "hist"])
    )
    print((s * 100).round(3).T.to_string())


if __name__ == "__main__":
    main()

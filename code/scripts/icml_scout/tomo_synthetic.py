# ruff: noqa: B023, E731
"""Can paths be recovered from the laws of window sums, maxima and minima alone? A synthetic check.

    CUDA_VISIBLE_DEVICES=0 /home/malzn/fm-envs/chronos3/bin/python code/scripts/icml_scout/tomo_synthetic.py

A known joint law is sampled (60,000 paths). Its per-step quantiles and the exact quantiles of the sum, max and
min over the query masks stand in for a perfectly coherent forecaster. The reconstruction sees only those
quantiles. It is scored against fresh draws of the true law by how well it reproduces functionals that were
never queried, and by the distance between the two sets of paths.

Laws (48 steps, margins vary by step):
  gauss_ar      Gaussian copula, AR(1) correlation 0.9
  gauss_mix     Gaussian copula, slowly decaying long-memory correlation plus a daily block structure
  t_copula      Student-t copula (3 d.o.f.), AR(1) correlation 0.8: tail dependence
  regime        a two-state switching level (one switch time, random), i.e. bimodal margins and paths that
                stay in a regime: the plant-on/plant-off picture
  irreversible  slow rise and sudden drop (a sawtooth with random phase): time-asymmetric dependence, which no
                query that is symmetric in its steps can identify
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tomo_infer import mask_family  # noqa: E402
from tomo_lib import OUT  # noqa: E402
from tomo_paths import (  # noqa: E402
    DEV,
    Aggregator,
    ar1_scores,
    implied_ar,
    mismatch,
    path_functionals,
    reorder,
    tomography,
)

T = 48
GRID = [0.0, 0.3, 0.5, 0.65, 0.75, 0.82, 0.88, 0.92, 0.95, 0.97, 0.985, 0.995]


def margins(u):
    """Uniform scores (n, T) -> values with step-dependent lognormal margins around a daily profile."""
    t = torch.arange(T, device=DEV)
    loc = 1.0 + 0.3 * torch.sin(2 * torch.pi * (t - 14) / T)
    sig = 0.08 + 0.06 * torch.cos(2 * torch.pi * t / T) ** 2
    zs = torch.distributions.Normal(0.0, 1.0).icdf(u.clamp(1e-6, 1 - 1e-6))
    return loc * torch.exp(sig * zs - 0.5 * sig**2)


def sample(law, n, gen):
    nd = torch.distributions.Normal(0.0, 1.0)
    eps = torch.randn(n, T, device=DEV, generator=gen)
    if law == "gauss_ar":
        return margins(nd.cdf(ar1_scores(eps[None], 0.9)[0]))
    if law == "gauss_mix":
        lag = (
            (torch.arange(T, device=DEV)[:, None] - torch.arange(T, device=DEV)[None, :])
            .abs()
            .float()
        )
        block = (
            torch.arange(T, device=DEV)[:, None] // 16 == torch.arange(T, device=DEV)[None, :] // 16
        ).float()
        c = 0.5 * (1 + lag) ** -0.4 + 0.3 * block + 0.2 * torch.eye(T, device=DEV)
        d = c.diagonal().sqrt()
        c = c / d[:, None] / d[None, :]
        return margins(nd.cdf(eps @ torch.linalg.cholesky(c).T))
    if law == "t_copula":
        z = ar1_scores(eps[None], 0.8)[0]
        chi = torch.distributions.Chi2(3.0).sample((n, 1)).to(DEV)
        tt = z / torch.sqrt(chi / 3.0)
        # every step has the same t margin, so the uniform scores are the within-step ranks
        return margins((tt.argsort(0).argsort(0).float() + 0.5) / n)
    if law == "regime":
        base = margins(nd.cdf(ar1_scores(eps[None], 0.7)[0]))
        on = torch.rand(n, 1, device=DEV, generator=gen) < 0.5  # state at the start
        switch = torch.randint(
            0, 3 * T, (n, 1), device=DEV, generator=gen
        )  # most paths never switch
        t = torch.arange(T, device=DEV)[None]
        state = torch.where(t >= switch, ~on, on)
        return base + 0.8 * state.float()
    if law == "irreversible":
        phase = torch.randint(0, 16, (n, 1), device=DEV, generator=gen)
        t = torch.arange(T, device=DEV)[None]
        saw = ((t + phase) % 16).float() / 16.0  # rises for 16 steps, then drops
        return margins(nd.cdf(0.5 * ar1_scores(eps[None], 0.5)[0])) + 0.6 * saw
    raise ValueError(law)


def main():
    gen = torch.Generator(device=DEV).manual_seed(11)
    masks, meta = mask_family()
    fit_k = np.flatnonzero(~meta.kind.str.startswith("held").to_numpy())
    agg = Aggregator(masks[fit_k])
    size = agg.m.sum(1)
    weight = torch.stack([1 / size**2, torch.ones_like(size), torch.ones_like(size)], dim=-1)[
        None, None
    ]
    n = 256
    u = (torch.arange(n, device=DEV) + 0.5) / n
    rows = []
    for law in ("gauss_ar", "gauss_mix", "t_copula", "regime", "irreversible"):
        truth = sample(law, 60000, gen)
        z = torch.quantile(truth, u, dim=0)[None]  # (1, n, T): exact margins, sorted
        target = torch.quantile(agg(truth[None])[0], u, dim=0)[
            None
        ]  # (1, n, K, 3): exact aggregate laws
        fresh = sample(law, 4000, gen)
        cap = torch.full((1,), 0.2, device=DEV)
        theta = z[0, n // 2].max()[None]
        f_fresh = path_functionals(fresh[None], cap, theta)
        eps = torch.randn(1, n, T, device=DEV, generator=gen)
        paths = {
            "independent": reorder(z, torch.rand(1, n, T, device=DEV, generator=gen)),
            "comonotone": z,
            "truth_sample": sample(law, n, gen)[None],
        }
        rho, _ = implied_ar(z, eps, target, agg, weight, GRID)
        paths["implied_ar"] = reorder(z, ar1_scores(eps, rho))
        for start in ("implied_ar", "independent"):
            for steps in (300, 3000):
                paths[f"tomo_{start}_{steps}"], _ = tomography(
                    z, paths[start], target, agg, weight, steps=steps
                )
        for name, x in paths.items():
            f = path_functionals(x, cap, theta)
            rec = {
                "law": law,
                "method": name,
                "rho": float(rho[0]),
                "fit_loss": float(mismatch(x, target, agg, weight)[0])
                if x.shape[1] == n
                else np.nan,
            }
            # distance in law of each functional: mean CRPS against fresh true draws minus the entropy term of the
            # truth = half the energy distance between the two one-dimensional laws
            for k in f:
                a, b = f[k][0], f_fresh[k][0]
                ab = (a[:, None] - b[None, :]).abs().mean()
                aa = (a[:, None] - a[None, :]).abs().mean()
                bb = (b[:, None] - b[None, :]).abs().mean()
                rec[k] = float(ab - 0.5 * aa - 0.5 * bb)
            # energy distance between the path ensembles (norm / sqrt(T))
            xa, xb = x[0], fresh
            d = lambda p, r: torch.cdist(p, r).div(T**0.5).mean()  # noqa: E731
            rec["path_energy_distance"] = float(d(xa, xb) - 0.5 * d(xa, xa) - 0.5 * d(xb, xb))
            # lag-1 and lag-8 rank correlations, and the upper-tail co-exceedance of neighbours at the 90% level
            r = xa.argsort(0).argsort(0).float()
            rt = xb.argsort(0).argsort(0).float()
            for lag in (1, 8):
                c = lambda q: float(
                    torch.stack(
                        [
                            torch.corrcoef(torch.stack([q[:, t], q[:, t + lag]]))[0, 1]  # noqa: B023, E731
                            for t in range(T - lag)
                        ]
                    ).mean()
                )  # noqa: B023
                rec[f"rank_corr_lag{lag}"] = c(r)
                rec[f"true_rank_corr_lag{lag}"] = c(rt)
            hi = lambda q, m: float(
                ((q[:, 1:] > 0.9 * m) & (q[:, :-1] > 0.9 * m)).float().mean() / 0.1
            )  # noqa: E731
            rec["tail_co"] = hi(r, n)
            rec["true_tail_co"] = hi(rt, len(rt))
            rows.append(rec)
        print(law, "done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "synthetic_recovery.csv", index=False)
    cols = [
        "fit_loss",
        "path_energy_distance",
        "peak",
        "energy",
        "trough",
        "ramp",
        "range",
        "shaved",
        "broad",
        "tpeak",
        "rank_corr_lag1",
        "true_rank_corr_lag1",
        "rank_corr_lag8",
        "true_rank_corr_lag8",
        "tail_co",
        "true_tail_co",
    ]
    pd.set_option("display.width", 250)
    for law, g in out.groupby("law", sort=False):
        print("\n", law, "implied rho", g.rho.iloc[0])
        print(
            (g.set_index("method")[cols] * np.array([1e4, 1e3] + [1e3] * 8 + [1] * 6))
            .round(2)
            .to_string()
        )


if __name__ == "__main__":
    main()

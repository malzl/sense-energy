# ruff: noqa: PD011
"""How far do the model's answers pin down a functional it was never asked about?

    CUDA_VISIBLE_DEVICES=0 /home/malzn/fm-envs/chronos3/bin/python code/scripts/icml_scout/tomo_identified.py

For a sample of site-days and for several path functionals g, two intervals for the forecast mean E[g(Y)]:

  margins only     the smallest and largest value over couplings of the per-step forecast margins (searched by
                   moving particles to lower or raise the mean of g, then reordering the margin draws)
  with answers     the smallest and largest value among ensembles that reproduce the model's aggregate forecasts
                   about as well as the plain reconstruction does (mismatch at most 1.25 times the reconstruction's)

Both are inner approximations of the identified sets (a search can miss the extremes), so the widths are lower
bounds. The ratio of the two widths says how much the aggregate answers narrow an unasked question.
"""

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
    implied_ar,
    mismatch,
    path_functionals,
    reorder,
)

GRID = [0.0, 0.5, 0.75, 0.88, 0.92, 0.95, 0.97, 0.985, 0.995]
TARGETS = ("shaved", "ramp", "range", "peak4h", "excess", "peak", "energy")


def search(
    z,
    init,
    cap,
    theta,
    key,
    sign,
    steps=300,
    lr=0.03,
    target=None,
    aggregator=None,
    weight=None,
    eta=0.0,
    margin_weight=1.0,
    exact=True,
):
    """Move particles to lower (sign=+1) or raise (sign=-1) the mean of functional ``key``.

    Without ``target``: the margins are the only constraint (the result is a reordering of the margin draws).
    With ``target``: the aggregate answers are matched as well and ``eta`` weighs the push on the functional."""
    x = init.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        g = path_functionals(x, cap, theta)[key].mean(1)
        loss = margin_weight * ((x.sort(dim=1).values - z) ** 2).mean(dim=(1, 2))  # noqa: PD011
        if target is None:
            loss = loss + sign * g
        else:
            loss = loss + mismatch(x, target, aggregator, weight) + sign * eta * g
        loss.sum().backward()
        opt.step()
    x = x.detach()
    return reorder(z, x) if exact else x


def main():
    torch.manual_seed(0)
    D = load("base_c8192_test")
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
    n = 64
    complete = np.flatnonzero(np.isfinite(obs).all(1))
    rng = np.random.default_rng(4)
    sample = np.sort(rng.choice(complete, 384, replace=False))
    rows, t0 = [], time.monotonic()
    for lo in range(0, len(sample), 96):
        idx = sample[lo : lo + 96]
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
        cap = torch.full((b,), 0.2, device=DEV)
        theta = torch.as_tensor(q[idx][:, :, 51].max(1), device=DEV, dtype=torch.float32) / sc
        rho, _ = implied_ar(z, eps, target, aggregator, weight, GRID)
        start = reorder(z, ar1_scores(eps, rho))
        # the plain reconciliation: reference value and reference mismatch
        x = start.clone().requires_grad_(True)
        opt = torch.optim.Adam([x], lr=0.03)
        for _ in range(300):
            opt.zero_grad()
            (
                mismatch(x, target, aggregator, weight)
                + mw * ((x.sort(dim=1).values - z) ** 2).mean(dim=(1, 2))
            ).sum().backward()  # noqa: PD011
            opt.step()
        recon = x.detach()
        base_fit = mismatch(recon, target, aggregator, weight)
        f_recon = path_functionals(recon, cap, theta)
        f_truth = path_functionals(y[:, None], cap, theta)
        for key in TARGETS:
            rec = {
                "case": idx,
                "functional": key,
                "recon": f_recon[key].mean(1).cpu().numpy(),
                "truth": f_truth[key][:, 0].cpu().numpy(),
            }
            for sign, name in ((1.0, "lo"), (-1.0, "hi")):
                m_only = search(z, start, cap, theta, key, sign)
                rec[f"margins_{name}"] = (
                    path_functionals(m_only, cap, theta)[key].mean(1).cpu().numpy()
                )
                # with answers: the strongest push whose mismatch stays within 1.25 times the reconstruction's
                best = f_recon[key].mean(1).clone()
                for eta in (0.01, 0.03, 0.1, 0.3):
                    xa = search(
                        z,
                        recon,
                        cap,
                        theta,
                        key,
                        sign,
                        target=target,
                        aggregator=aggregator,
                        weight=weight,
                        eta=eta,
                        margin_weight=mw,
                        exact=False,
                    )
                    ok = mismatch(xa, target, aggregator, weight) <= 1.25 * base_fit
                    val = path_functionals(xa, cap, theta)[key].mean(1)
                    better = ok & ((val < best) if sign > 0 else (val > best))
                    best = torch.where(better, val, best)
                rec[f"answers_{name}"] = best.cpu().numpy()
            rows.append(pd.DataFrame(rec))
        print(f"{lo + b}/{len(sample)} ({time.monotonic() - t0:.0f}s)", flush=True)
    out = pd.concat(rows, ignore_index=True)
    out["w_margins"] = out.margins_hi - out.margins_lo
    out["w_answers"] = out.answers_hi - out.answers_lo
    out.to_parquet(OUT / "identified_base_c8192.parquet")
    g = out.groupby("functional")
    tab = pd.DataFrame(
        {
            "mean_recon": g.recon.mean(),
            "width_margins": g.w_margins.mean(),
            "width_answers": g.w_answers.mean(),
            "ratio": g.w_answers.mean() / g.w_margins.mean(),
            "median_ratio": g.apply(
                lambda d: np.median(d.w_answers / d.w_margins.clip(lower=1e-9))
            ),
        }
    )
    pd.set_option("display.width", 200)
    print((tab * np.array([100, 100, 100, 1, 1])).round(3).to_string())


if __name__ == "__main__":
    main()

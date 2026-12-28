# ruff: noqa: B023, B905
"""Coherent site-and-trust scenarios: cross-site dependence read from the forecast of the trust total.

    CUDA_VISIBLE_DEVICES=0 /home/malzn/fm-envs/chronos3/bin/python code/scripts/icml_scout/tomo_trust.py

A trust is a group of 2 to 16 sites. The model forecasts each site, and separately the trust total (the sum of the
sites' histories as one series), each with per-step quantiles and aggregate (sum, max, min) quantiles.

Every method below builds 64 joint scenarios for all sites of a trust; the trust scenario is the sum over sites, so
sites and trust are coherent by construction. The methods differ in the dependence within a site (over the 48
half-hours) and across sites:

  bu_independent        independent over half-hours and sites
  bu_schaake_own        within site: ranks of the site's last 64 forecast-error days; across sites: random pairing
  bu_schaake_shared     within and across sites: ranks of the last 64 days on which the whole trust was complete,
                        the same day for all sites (the history-based joint coupling)
  bu_tomo_indep         within site: reconstruction from the site's own aggregate forecasts; across: random pairing
  bu_tomo_implied       same within site; across sites a one-factor coupling whose single parameter is chosen, per
                        forecast, so that the summed scenarios match the model's forecast of the trust total
  bu_tomo_refined       ``bu_tomo_implied`` followed by a search over pairings of whole site paths that lowers the
                        mismatch with the trust-total forecasts further (site paths are never altered)
  direct                the model's own forecast of the trust total (not coherent with the sites)

No method except the two ``schaake`` ones uses past forecast errors. Target readings enter those and the scores.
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
    crps_samples,
    energy_variogram,
    head_quantile_fn,
    implied_ar,
    path_functionals,
    pit,
    quantile_crps_t,
    reorder,
    tomography,
)

N = 64
EVERY = 2  # score every second eligible trust-day
GRID = [0.0, 0.3, 0.5, 0.65, 0.75, 0.82, 0.88, 0.92, 0.95, 0.97, 0.985, 0.995]
XGRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97, 1.0]


def trust_mismatch(total, z_total, target, aggregator, weight):
    """Distance between summed scenarios ``total`` (N, 48) and the trust forecast: per-step margins and aggregates."""
    step = ((total.sort(dim=0).values - z_total) ** 2).mean()  # noqa: PD011
    f = aggregator(total[None]).sort(dim=1).values  # (1, N, K, 3)  # noqa: PD011
    return step + (((f - target) ** 2) * weight).mean()


def pair_by_factor(paths, order, rho, common, noise):
    """Pair site paths (m, N, 48) across sites with a one-factor Gaussian coupling of their ranks along ``order``
    (m, N): the n-th scenario takes, at site i, the path whose rank equals the rank of its coupled score."""
    score = np.sqrt(rho) * common[None, :] + np.sqrt(1 - rho) * noise  # (m, N)
    want = score.argsort(dim=1).argsort(dim=1)  # rank wanted for scenario n at site i
    by_rank = order.argsort(dim=1)  # path index holding each rank
    pick = torch.gather(by_rank, 1, want)  # (m, N)
    return torch.gather(paths, 1, pick[:, :, None].expand(-1, -1, paths.shape[2])), pick


def refine_pairing(paths, pick, z_total, target, aggregator, weight, sweeps=2):
    """Greedy swaps of whole paths between scenarios, one site at a time, accepted when they lower the mismatch."""
    m, n, _ = paths.shape
    cur = torch.gather(paths, 1, pick[:, :, None].expand(-1, -1, paths.shape[2]))
    best = trust_mismatch(cur.sum(0), z_total, target, aggregator, weight)
    gen = torch.Generator(device=DEV).manual_seed(5)
    for _ in range(sweeps):
        for i in torch.randperm(m, generator=gen, device=DEV).tolist():
            for _ in range(n // 4):
                a, b = torch.randint(0, n, (2,), generator=gen, device=DEV).tolist()
                if a == b:
                    continue
                trial = cur.clone()
                trial[i, [a, b]] = cur[i, [b, a]]
                loss = trust_mismatch(trial.sum(0), z_total, target, aggregator, weight)
                if loss < best:
                    best, cur = loss, trial
    return cur


def main():
    torch.manual_seed(0)
    S = load("base_c8192_test")
    d = OUT / "cache" / "base_c8192_test_trust"
    tc = pd.read_parquet(d / "cases.parquet")
    parts = sorted(d.glob("part_*.npz"))
    tq = np.concatenate([np.load(p)["q"] for p in parts])
    tagg = np.concatenate([np.load(p)["agg"] for p in parts])
    meta, masks = S["meta"], S["masks"]
    fit_k = np.flatnonzero(~meta.kind.str.startswith("held").to_numpy())
    day_k = int(np.flatnonzero((meta.kind == "window") & (meta["size"] == 48))[0])
    aggregator = Aggregator(masks[fit_k])
    size = aggregator.m.sum(1)
    weight = torch.stack([1 / size**2, torch.ones_like(size), torch.ones_like(size)], dim=-1)[
        None, None
    ]
    al = torch.as_tensor(S["agg_levels"], device=DEV, dtype=torch.float32)
    roster = pd.read_csv(V2 / "roster.csv").set_index("j")
    scale = roster.scale_kwh.to_numpy().astype(np.float32)

    sc_cases, q, agg, obs = S["cases"], S["q"], S["agg"], S["obs"]
    u = pit(q, S["levels"], obs)
    site_idx = {
        (int(j), dday): i
        for i, (j, dday) in enumerate(zip(sc_cases.j.to_numpy(), sc_cases.day.to_numpy()))
    }  # noqa: B905
    complete = np.isfinite(obs).all(1)
    by_site = {}
    for j in np.unique(sc_cases.j):
        idx = np.flatnonzero((sc_cases.j.to_numpy() == j) & complete)
        by_site[int(j)] = idx[np.argsort(sc_cases.day.to_numpy()[idx])]

    rows, t0 = [], time.monotonic()
    for trust, g in tc.groupby("trust", sort=False):
        g = g.sort_values("day")
        members = [int(v) for v in g.members.iloc[0]]
        m = len(members)
        tscale = float(scale[members].sum())
        days = g.day.to_numpy()
        for pos in range(N, len(g), EVERY):
            day = days[pos]
            case = g.index[pos]
            sidx = np.array([site_idx[(j, day)] for j in members])
            shared = [
                np.array([site_idx[(j, dd)] for dd in days[pos - N : pos]]) for j in members
            ]  # (m, N)
            own = []
            for j, i in zip(members, sidx):  # noqa: B007, B905
                p_ = by_site[j][: np.searchsorted(sc_cases.day.to_numpy()[by_site[j]], day)]
                own.append(p_[-N:])
            if min(len(o) for o in own) < N:
                continue
            sc = torch.as_tensor(scale[members], device=DEV)
            z = torch.as_tensor(
                margin_draws(q[sidx], S["levels"], N), device=DEV, dtype=torch.float32
            )  # kWh
            zn = z / sc[:, None, None]
            a = torch.as_tensor(agg[sidx][:, fit_k], device=DEV) / sc[:, None, None, None]
            target = head_quantile_fn(a, S["agg_levels"], N)
            eps = torch.randn(m, N, 48, device=DEV)
            y_sites = torch.as_tensor(obs[sidx], device=DEV, dtype=torch.float32)  # (m, 48) kWh
            y = (
                y_sites.sum(0) / tscale
            )  # trust total in units of the trust's mean half-hourly import

            within = {}
            within["independent"] = reorder(zn, torch.rand(m, N, 48, device=DEV))
            t_own = torch.as_tensor(np.stack([u[o] for o in own]), device=DEV, dtype=torch.float32)
            within["schaake_own"] = reorder(zn, t_own + 1e-6 * torch.rand_like(t_own))
            t_sh = torch.as_tensor(
                np.stack([u[s] for s in shared]), device=DEV, dtype=torch.float32
            )
            within["schaake_shared"] = reorder(zn, t_sh + 1e-6 * torch.rand_like(t_sh))
            rho, _ = implied_ar(zn, eps, target, aggregator, weight, GRID)
            within["tomo"], _ = tomography(
                zn, reorder(zn, ar1_scores(eps, rho)), target, aggregator, weight, steps=300
            )

            # trust-level answers, in trust units
            zt = (
                torch.as_tensor(
                    margin_draws(tq[[case]], S["levels"], N), device=DEV, dtype=torch.float32
                )[0]
                / tscale
            )
            ta_all = torch.as_tensor(tagg[[case]], device=DEV) / tscale  # (1, K_all, 3, L)
            ttarget = head_quantile_fn(ta_all[:, fit_k], S["agg_levels"], N)

            def total_of(paths):  # (m, N, 48) in site units -> (N, 48) in trust units
                return (paths * sc[:, None, None]).sum(0) / tscale  # noqa: B023

            perm = lambda x: torch.stack([x[i, torch.randperm(N, device=DEV)] for i in range(m)])  # noqa: B023, E731
            totals = {
                "bu_independent": total_of(within["independent"]),
                "bu_schaake_own": total_of(perm(within["schaake_own"])),
                "bu_schaake_shared": total_of(within["schaake_shared"]),
                "bu_tomo_indep": total_of(perm(within["tomo"])),
            }
            # one-factor coupling of the site paths, ordered by their daily energy
            tomo = within["tomo"]
            order = tomo.sum(-1).argsort(dim=1).argsort(dim=1)
            common, noise = torch.randn(N, device=DEV), torch.randn(m, N, device=DEV)
            best = None
            for rx in XGRID:
                paired, pick = pair_by_factor(tomo, order, rx, common, noise)
                loss = trust_mismatch(total_of(paired), zt, ttarget, aggregator, weight)
                if best is None or loss < best[0]:
                    best = (loss, rx, paired, pick)
            totals["bu_tomo_implied"] = total_of(best[2])
            refined = refine_pairing(
                tomo * sc[:, None, None] / tscale, best[3], zt, ttarget, aggregator, weight
            )
            totals["bu_tomo_refined"] = refined.sum(0)
            # for reference: the history-based coupling, scored against the same trust answers
            rho_x = best[1]

            cap = torch.full((1,), 0.2, device=DEV)
            theta = zt[N // 2].max()[None]
            fy = path_functionals(y[None, None], cap, theta)
            truth_day = torch.stack([y.sum(), y.amax(), y.amin()])[None]

            def record(name, day_q, step_crps, extra):
                cd = quantile_crps_t(day_q, truth_day, al)[0]  # noqa: B023
                rec = dict(
                    trust=trust,
                    day=day,
                    m=m,
                    method=name,
                    energy_q=float(cd[0]),
                    peak_q=float(cd[1]),  # noqa: B023
                    trough_q=float(cd[2]),
                    step_crps=float(step_crps),
                    rho_x=rho_x,
                )  # noqa: B023
                rec.update(extra)
                rows.append(rec)

            lv = torch.as_tensor(S["levels"], device=DEV, dtype=torch.float32)
            tq_t = torch.as_tensor(tq[case], device=DEV) / tscale  # (48, 103)
            record("direct", ta_all[:, day_k], quantile_crps_t(tq_t, y, lv).mean(), {})
            for name, tot in totals.items():
                x = tot[None]
                f = path_functionals(x, cap, theta)
                es, vs = energy_variogram(x, y[None])
                extra = {
                    "energy_score": float(es),
                    "variogram": float(vs),
                    "mismatch": float(trust_mismatch(tot, zt, ttarget, aggregator, weight)),
                }
                for k, v in f.items():
                    extra[k] = float(crps_samples(v, fy[k][:, 0]))
                day_s = torch.stack([x.sum(-1), x.amax(-1), x.amin(-1)], dim=-1)
                day_q = torch.quantile(day_s, al, dim=1).permute(1, 2, 0)
                record(name, day_q, crps_samples(tot.T, y).mean(), extra)
        print(f"{trust}: done ({time.monotonic() - t0:.0f}s, {len(rows)} rows)", flush=True)
    out = pd.DataFrame(rows)
    out.to_parquet(OUT / "scores_trust_base_c8192.parquet")
    num = out.drop(columns=["trust", "day", "m", "rho_x"]).groupby("method").mean(numeric_only=True)
    pd.set_option("display.width", 250)
    print("trust-days scored:", out[["trust", "day"]].drop_duplicates().shape[0])
    print((num * 100).round(3).T.to_string())
    # equal weight per trust
    eq = (
        out.drop(columns=["day", "m", "rho_x"])
        .groupby(["trust", "method"])
        .mean(numeric_only=True)
        .groupby("method")
        .mean()
    )
    print("equal weight per trust")
    print((eq * 100).round(3).T.to_string())
    print(
        "implied cross-site parameter:",
        out[out.method == "direct"].rho_x.describe().round(3).to_dict(),
    )


if __name__ == "__main__":
    main()

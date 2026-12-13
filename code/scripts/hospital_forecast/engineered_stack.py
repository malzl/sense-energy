"""Prequential quantile combinations of independent model outputs, updated from closed days."""

import argparse

import numpy as np
import pandas as pd
from design import DATES, load
from engineered_scores import SitePanel
from horizon_design import LEADS, TZ, at_lead, path_for
from scipy.optimize import minimize
from spatial import LEVELS
from windows import save_predictions

ARMS = {
    "fixed_pair": ("chronos", "tree"),
    "learned_pair": ("chronos", "tree"),
    "fixed_season_pair": ("chronos", "season_tree"),
    "learned_season_pair": ("chronos", "season_tree"),
    "learned_cal": ("chronos", "tree", "emos"),
    "raw_inputs": ("chronos", "tree", "emos", "own", "raw_epi"),
    "transformed_inputs": ("chronos", "tree", "emos", "gp", "projected_epi"),
}


def combine_weights(grids, y, scales, site):
    # Approximate integrated pinball loss with midpoint-cell weights on the quantile grid.
    # Shrink toward the fixed two-model average.
    order = np.arange(len(y))
    if len(order) > 8192:
        order = np.random.default_rng(413).choice(order, 8192, replace=False)
    obs = y[order] / scales[order]
    x = np.ascontiguousarray(np.stack([g[order] / scales[order, None] for g in grids], axis=-1))
    j = site[order]
    site_weights = 1 / np.bincount(j)[j]
    site_weights /= site_weights.sum()
    cuts = np.r_[0, (LEVELS[1:] + LEVELS[:-1]) / 2, 1]
    mass = site_weights[:, None] * np.diff(cuts)[None, :]
    prior = np.r_[0.5, 0.5, np.zeros(len(grids) - 2)]

    def objective(w):
        error = obs[:, None] - x @ w
        z = LEVELS - (error < 0)
        return (
            2 * np.sum(mass * error * z) + 0.001 * np.sum((w - prior) ** 2),
            -2 * np.einsum("ij,ijk->k", mass * z, x) + 0.002 * (w - prior),
        )

    sol = minimize(
        objective,
        prior,
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * len(grids),
        constraints=[
            {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)}
        ],
        options={"maxiter": 80, "ftol": 1e-8},
    )
    if not sol.success:
        raise ValueError(f"Quantile combination failed: {sol.message}")
    w = np.maximum(sol.x, 0)
    return w / w.sum()


def run(study):
    out, k, a = load(study)
    test = k[k.split.eq("test")].reset_index(drop=True)
    panel = SitePanel(test, a)
    row, col = np.where(panel.mask)
    site = test.j.to_numpy()[row]
    local = (
        pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert(TZ).tz_localize(None).normalize()
    )
    trained = (local >= DATES[study][0]) & (local <= DATES[study][1])
    scales = np.maximum(np.nanmean(a["y"][trained], axis=0, dtype="float64"), 0.1)[site]
    closing = (test.day + pd.Timedelta(days=1)).dt.tz_localize(TZ)
    dest = out / "engineering"
    scores, paired, weights = [], [], []
    for h in LEADS:
        folder = dest / f"d{h:02d}"
        paths = {
            "chronos": path_for(out, "chronos2_load", h),
            "tree": path_for(out, "lgb_q_calendar", h),
            "season_tree": folder / "resp_season_area.npy",
            "t0": path_for(out, "t0gamma_load", h),
            "timestral": path_for(out, "timestral_load", h),
            "emos": dest / f"cal_d{h:02d}_emos.npy",
            "own": folder / "spatial_own.npy",
            "gp": folder / "spatial_gp.npy",
            "raw_epi": folder / "resp_raw.npy",
            "projected_epi": folder / "resp_projected.npy",
        }
        sources = {s: np.load(f, mmap_mode="r") for s, f in paths.items()}
        issue = at_lead(test, a, h).issue
        group = (test.day - test.day.min()).dt.days // 28
        stored = {}
        singles = {m: (m,) for m in ("chronos", "tree", "season_tree", "t0", "timestral")}
        for arm, members in {**singles, **ARMS}.items():
            grids = [sources[m] for m in members]
            if len(grids) == 1:
                result = grids[0]
            else:
                result = np.zeros(grids[0].shape, dtype="float32")
                for _, indices in group.groupby(group).groups.items():
                    cutoff = issue.iloc[indices].min()
                    past = (closing <= cutoff) & (closing > cutoff - pd.Timedelta(days=120))
                    idx = np.flatnonzero(past.to_numpy()[row])
                    dates = test.day.iloc[row[idx]]
                    learned = not arm.startswith("fixed_") and dates.nunique() >= 5
                    w = np.r_[0.5, 0.5, np.zeros(len(members) - 2)]
                    if learned:
                        w = combine_weights(
                            [g[row[idx], col[idx]] for g in grids],
                            panel.y[idx],
                            scales[idx],
                            site[idx],
                        )
                    for m, g, wm in zip(members, grids, w, strict=True):
                        result[indices] += wm * g[indices]
                        weights.append(
                            dict(
                                lead=h,
                                model=arm,
                                source=m,
                                weight=wm,
                                updated=learned,
                                issue=cutoff,
                                first_target=test.day.iloc[indices].min(),
                                prior_dates=dates.nunique(),
                                prior_halfhours=len(idx),
                                latest_verified_day=dates.max() if len(dates) else pd.NaT,
                            )
                        )
                if arm in {"learned_pair", "transformed_inputs"}:
                    save_predictions(folder, "stack_" + arm, result)
            s, b = panel.evaluate(result)
            scores.append(dict(lead=h, model=arm, **s))
            refs = {
                "tree": ["chronos"],
                "fixed_pair": ["chronos", "tree"],
                "learned_pair": ["fixed_pair", "chronos", "tree"],
                "fixed_season_pair": ["fixed_pair", "chronos", "season_tree", "t0", "timestral"],
                "learned_season_pair": [
                    "fixed_season_pair",
                    "learned_pair",
                    "chronos",
                    "season_tree",
                ],
                "learned_cal": ["learned_pair"],
                "raw_inputs": ["learned_pair", "learned_cal", "learned_season_pair"],
                "transformed_inputs": [
                    "raw_inputs",
                    "learned_cal",
                    "learned_pair",
                    "fixed_pair",
                    "fixed_season_pair",
                    "learned_season_pair",
                    "chronos",
                    "tree",
                ],
            }
            for ref in refs.get(arm, []):
                paired.extend(
                    dict(lead=h, model=arm, reference=ref, **v)
                    for v in panel.compare(b, stored[ref])
                )
            stored[arm] = b
        print(study, h, "stacked", flush=True)
    for name, data in [("scores", scores), ("paired", paired), ("weights", weights)]:
        pd.DataFrame(data).to_csv(dest / ("stack_" + name + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", choices=list(DATES), nargs="+", default=list(DATES))
    for study in p.parse_args().studies:
        run(study)

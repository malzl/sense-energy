"""Paired date-block and crossed trust/date intervals for held-out site nMAE.

After running the trust-transfer experiment, run this script with the project Python.
It reads the saved point predictions and the original meter extract and prints aggregate JSON.
"""

import json

import numpy as np
import pandas as pd

from sense_energy.experiments.trust_transfer import OUTPUT, schedule
from sense_energy.experiments.trust_transfer_data import case_eligibility, load_transfer_panel

DRAWS = 2000
BLOCK = 6
SEED = 20261124
CONTRASTS = (
    ("chronos2_6w", "pooled_gbm_6w"),
    ("chronos2_6w", "chronos2_2w"),
    ("chronos2_12w", "chronos2_6w"),
)


def matched_errors(contrasts=CONTRASTS, extra_dir=None):
    panel = load_transfer_panel()
    origins = schedule(panel)["test"]
    eligible = case_eligibility(panel, origins).to_numpy()
    lengths = [len(origin.target_pos) for origin in origins]
    truth = 2 * panel.actual.iloc[np.concatenate([origin.target_pos for origin in origins])]
    actual = truth.to_numpy(dtype=float)
    mask = np.repeat(eligible, lengths, axis=0) & np.isfinite(actual)
    starts = np.cumsum([0, *lengths[:-1]])
    denominators = np.add.reduceat(np.where(mask, actual, 0), starts, axis=0)
    errors = {}
    for method in sorted({name for pair in contrasts for name in pair}):
        if method.startswith(("timestral_", "t0gamma_")):
            frame = pd.read_parquet(extra_dir / f"{method}.parquet").xs("q50", level=1, axis=1)
        else:
            frame = pd.read_parquet(OUTPUT / f"{method}.parquet")
        if method.startswith("chronos2"):
            frame = frame["q50"]
        prediction = frame.loc[truth.index, truth.columns].to_numpy(dtype=float)
        if not np.isfinite(prediction[mask]).all():
            raise ValueError(f"Missing {method} forecast on the common evaluation mask")
        errors[method] = np.add.reduceat(np.where(mask, abs(prediction - actual), 0), starts)
    trusts = panel.cohort.loc[truth.columns, "trust_id"]
    if trusts.isna().any():
        raise ValueError("Every enrolled site must have a trust for the crossed bootstrap")
    issues = pd.DatetimeIndex([origin.issue_time for origin in origins])
    return denominators, errors, trusts, int(mask.sum()), issues


def resample_counts(indices, n):
    return np.array([np.bincount(row, minlength=n) for row in indices])


def main(contrasts=CONTRASTS, extra_dir=None, release_start="2025-10-21"):
    demand, errors, trust_ids, observations, issues = matched_errors(contrasts, extra_dir)
    n_dates, n_sites = demand.shape
    trusts, site_to_trust = np.unique(trust_ids, return_inverse=True)
    n_trusts = len(trusts)
    rng = np.random.default_rng(SEED)
    starts = rng.integers(n_dates, size=(DRAWS, (n_dates + BLOCK - 1) // BLOCK))
    dates = ((starts[:, :, None] + np.arange(BLOCK)) % n_dates).reshape(DRAWS, -1)[:, :n_dates]
    date_weights = resample_counts(dates, n_dates)
    trust_weights = resample_counts(rng.integers(n_trusts, size=(DRAWS, n_trusts)), n_trusts)
    sampled_demand = date_weights @ demand
    evaluable = sampled_demand > 0
    crossed_weights = np.where(evaluable, trust_weights[:, site_to_trust], 0)
    if not (demand.sum(axis=0) > 0).all() or (crossed_weights.sum(axis=1) == 0).any():
        raise ValueError("The cohort or a crossed draw has insufficient observed demand")

    results = {}
    for first, second in contrasts:
        difference = 100 * (errors[first] - errors[second])
        site_differences = np.divide(
            date_weights @ difference,
            sampled_demand,
            where=evaluable,
            out=np.zeros_like(sampled_demand),
        )
        date_only = site_differences.sum(axis=1) / evaluable.sum(axis=1)
        crossed = (site_differences * crossed_weights).sum(axis=1) / crossed_weights.sum(axis=1)
        results[f"{first}_minus_{second}"] = {
            "estimate_pp": float(np.mean(difference.sum(axis=0) / demand.sum(axis=0))),
            "date_block_95_pp": np.quantile(date_only, [0.025, 0.975]).tolist(),
            "crossed_trust_and_date_95_pp": np.quantile(crossed, [0.025, 0.975]).tolist(),
        }
    # Start the day after the public release (20 October 2025) to avoid
    # assuming the exact time that the checkpoint became available.
    post_release = issues >= pd.Timestamp(release_start, tz="UTC")
    after = demand[post_release].sum(axis=0)
    observed = after > 0
    return {
        "metric": "paired difference in equal-site nMAE, percentage points",
        "matched_half_hours": observations,
        "sites": n_sites,
        "trusts": n_trusts,
        "origins": n_dates,
        "draws": DRAWS,
        "seed": SEED,
        "circular_block_length_origins": BLOCK,
        "date_draws_missing_at_least_one_site": int((~evaluable).any(axis=1).sum()),
        "contrasts": results,
        "post_release_origins": int(post_release.sum()),
        "post_release_observed_sites": int(observed.sum()),
        "post_release_site_nmae_pct": {
            name: float(np.mean(100 * error[post_release].sum(axis=0)[observed] / after[observed]))
            if observed.any()
            else None
            for name, error in errors.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))

"""Screen saved adjacent pairs for impossible combinations of forecast quantiles.

Run from the repository with .venv/bin/python -B results/papers/icml_literature_review/check_pair.py
Add --tolerance 0 .001 .01 for sensitivity to the size of the permitted quantile error.
Only reads the licensed local cache and prints aggregate counts. No model or GPU is used.

For each x, F_X(x)+F_Y(x) = F_min(x)+F_max(x) under any bivariate law.
For reported quantiles q_p, allowing absolute error e per quantile, bounds on F(x) are
max({0} U {p: q_p <= x-e}) and min({1} U {p: q_p > x+e}). Disjoint intervals for
the two sums certify that no common law can give these four sets of quantiles.
Failure to reject is inconclusive. The bounds do not interpolate between quantile levels.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "results" / "experiments"
HOSPITAL = EXP / "hospital_forecast_v2"
CACHE = EXP / "icml_scout" / "tomography" / "cache"
N = 1000  # exact integer units for the saved probability grids


def levels(raw):
    p = np.rint(N * raw).astype(int)
    assert np.max(np.abs(p / N - raw)) < 1e-6
    assert (np.diff(np.r_[0, p, N]) > 0).all()
    return p


def gap(positive, p, negative, m, tol):
    """Maximum over all thresholds of a lower CDF sum minus an upper CDF sum."""
    # Each input contains both variables concatenated along the quantile axis.
    # The upper envelopes start at m[0] and jump at q-e. The lower envelopes start
    # at zero and jump at q+e. Subtract upper jumps first at tied thresholds so
    # intermediate values can never inflate the maximum. Initial gap is nonpositive.
    jumps = np.r_[np.tile(-np.diff(np.r_[m, N]), 2), np.tile(np.diff(np.r_[0, p]), 2)]
    x = np.concatenate((negative - tol[..., None], positive + tol[..., None]), axis=-1)
    order = x.argsort(axis=-1, kind="stable")
    values = np.cumsum(jumps.astype(np.int16)[order], axis=-1, dtype=np.int16)
    return np.maximum(0, values.max(axis=-1) - 2 * m[0])


def five(q, a, p, m, tol):
    """Smaller screen using the midpoint of each pair of corresponding quantiles."""

    def bounds(z, lv, x):
        lo = np.r_[0, lv][(z <= (x - tol)[..., None]).sum(-1)]
        hi = np.r_[lv, N][(z <= (x + tol)[..., None]).sum(-1)]
        return lo, hi

    largest = np.zeros(q[:, :-1, 0].shape, dtype=int)
    for level in [100, 250, 500, 750, 900]:
        i = np.flatnonzero(p == level).item()
        x = (q[:, :-1, i] + q[:, 1:, i]) / 2
        l1, h1 = bounds(q[:, :-1], p, x)
        l2, h2 = bounds(q[:, 1:], p, x)
        lm, hm = bounds(a[:, :, 1], m, x)
        ls, hs = bounds(a[:, :, 2], m, x)
        largest = np.maximum(largest, np.maximum(l1 + l2 - hm - hs, lm + ls - h1 - h2))
    return largest


def report(label, failed, usable, sample):
    use = usable & sample[:, None]
    fail = failed & use
    pair_count, day_count = use.sum(), use.any(1).sum()
    print(
        f"{label} | {fail.sum():,}/{pair_count:,} adjacent pairs "
        f"({100 * fail.sum() / pair_count:.3f}%) | "
        f"{fail.any(1).sum():,}/{day_count:,} site-days "
        f"({100 * fail.any(1).sum() / day_count:.3f}%)"
    )


def main(folder, tolerances):
    cases = pd.read_parquet(folder / "cases.parquet")
    p = levels(np.load(folder / "levels.npy"))
    m = levels(np.load(folder / "agg_levels.npy"))
    mask = np.load(folder / "masks.npy")
    adjacent = np.arange(48)[None, :] - np.arange(47)[:, None]
    assert np.array_equal(mask[:47], (adjacent == 0) | (adjacent == 1))
    with np.load(HOSPITAL / "panel.npz") as f:
        y = f["y"]
    ix = cases["first"].to_numpy()[:, None] + np.arange(48)
    complete = np.isfinite(y[ix, cases.j.to_numpy()[:, None]]).all(1)
    ordered = cases[complete].sort_values(["j", "day"])
    comparison = np.zeros(len(cases), bool)
    comparison[ordered.index[ordered.groupby("j").cumcount() >= 64]] = True
    scale = cases.j.map(pd.read_csv(HOSPITAL / "roster.csv").set_index("j").scale_kwh).to_numpy()
    assert np.isfinite(scale).all() and (scale > 0).all()
    screens = np.zeros((len(tolerances), 2, len(cases), 47), dtype=np.int16)
    crossed = np.zeros((len(cases), 47), bool)
    offset = 0
    for chunk in sorted(folder.glob("part_*.npz")):
        assert int(chunk.stem.split("_")[-1]) == offset
        with np.load(chunk) as data:
            q, a = data["q"], data["agg"][:, :47]
        assert np.isfinite(q).all() and np.isfinite(a).all()
        block = slice(offset, offset + len(q))
        bad = (np.diff(q, axis=-1) < 0).any(-1)
        crossed[block] = bad[:, :-1] | bad[:, 1:] | (np.diff(a, axis=-1) < 0).any((-1, -2))
        marg = np.concatenate((q[:, :-1], q[:, 1:]), -1)
        extrema = np.concatenate((a[:, :, 1], a[:, :, 2]), -1)
        for i, tol in enumerate(tolerances):
            e = scale[block, None] * tol
            small = five(q, a, p, m, e)
            full = np.maximum(gap(marg, p, extrema, m, e), gap(extrema, m, marg, p, e))
            assert ((small <= full) | crossed[block]).all()
            screens[i, 0, block] = small
            screens[i, 1, block] = full
        offset += len(q)
    assert offset == len(cases)
    print(
        f"{folder.name} | crossed forecasts in {crossed.sum():,}/{crossed.size:,} pairs "
        "(including adjacent sums) | crossed pairs excluded"
    )
    for name, sample in [("complete", complete), ("comparison", comparison)]:
        for tol, (small, full) in zip(tolerances, screens):
            print(f"{name} | absolute quantile tolerance {100 * tol:g}% of site scale")
            report("five thresholds", small > 0, ~crossed, sample)
            report("all thresholds", full > 0, ~crossed, sample)
            report("all, CDF sum gap >= 0.05", full >= 50, ~crossed, sample)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=CACHE / "base_c8192_test")
    parser.add_argument("--tolerance", type=float, nargs="+", default=[0.001])
    args = parser.parse_args()
    assert min(args.tolerance) >= 0
    main(args.folder, args.tolerance)

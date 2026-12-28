"""Re-evaluate coincident peaks using every native probability of the day-ahead forecast.

Run from the repository root with .venv/bin/python -B code/scripts/hospital_profiles/native_trusts.py.
The only outputs are anonymous aggregate scores. Validate the calculation against the original
13-point run before changing the marginal grid. A second 13-point check uses the replay itself.
"""

import sys

import numpy as np
import pandas as pd
from cohort import OUT, PANEL, ROOT

HIERARCHY = ROOT / "results/papers/clinical_forecasting/hierarchy"
sys.path.insert(0, str(HIERARCHY))
from _paths import interpolate  # noqa: E402
from common import LEVELS, load_panel  # noqa: E402
from compute import MID, ORIGIN, K, N, bootstrap  # noqa: E402
from score import crps13, native_forecast, test_cases  # noqa: E402


def evaluate(cases, y, roster, q, levels):
    """Match complete days within each trust, with no donors more recent than D-2."""
    groups = [g.sort_values("j") for _, g in roster.groupby("trust") if len(g) > 1]
    result = np.full((N, len(groups), 2, 4), np.nan)
    lo, mid, hi = np.searchsorted(levels, [0.1, 0.5, 0.9])
    np.testing.assert_array_equal(levels[[lo, mid, hi]], [0.1, 0.5, 0.9])
    for r, group in enumerate(groups):
        subset = cases[cases.j.isin(group.j) & ~cases.clock_change & cases.observed.eq(48)]
        table = subset.reset_index(names="row").pivot(index="day", columns="j", values="row")
        table = table.reindex(columns=group.j).dropna()
        d = (pd.DatetimeIndex(table.index) - ORIGIN).days.to_numpy()
        end = np.searchsorted(d, d - 2, side="right")
        t = np.flatnonzero(end >= K)
        donors = end[t, None] + np.arange(-K, 0)
        assert np.all(d[donors] <= d[t, None] - 2)
        ix = table.to_numpy(dtype=int)
        obs = y[
            cases["first"].to_numpy()[ix, None] + np.arange(48), group.j.to_numpy()[None, :, None]
        ].astype(float)
        z = q[ix].astype(float)
        scales = group.scale_kwh.to_numpy()
        err = (obs - z[..., mid]) / np.maximum(
            z[..., hi] - z[..., lo], 0.01 * scales[None, :, None]
        )
        ranks = err[donors].transpose(0, 2, 3, 1).argsort(-1, kind="stable").argsort(-1)
        draws = np.take_along_axis(interpolate(MID, levels, z[t]), ranks, axis=-1)
        paths = draws.sum(axis=1)
        truth = obs[t].sum(axis=1)
        for k, (target, sample) in enumerate([(truth, paths), (truth.max(1), paths.max(1))]):
            grid = interpolate(levels, MID, np.sort(sample, axis=-1))
            crps = crps13(target.ravel(), grid.reshape(-1, len(levels)), levels).reshape(
                target.shape
            )
            cover = (target >= grid[..., lo]) & (target <= grid[..., hi])
            width = (grid[..., hi] - grid[..., lo]) / scales.sum()
            mae = np.abs(grid[..., mid] - target) / scales.sum()
            scores = np.stack([crps / scales.sum(), cover, width, mae], axis=-1)
            result[d[t], r, k] = 100 * scores.reshape(len(t), -1, 4).mean(axis=1)
    assert result.shape[1] == 12 and np.isfinite(result).sum() == 1924 * 8
    return result


def main():
    a, roster = load_panel()
    cases = test_cases(1)
    name = "large_c32768_temp"
    old = np.load(PANEL / "forecasts/d01" / f"{name}.npy")
    native, levels = native_forecast(1, name, cases)
    idx = np.searchsorted(levels, LEVELS)
    np.testing.assert_array_equal(levels[idx], LEVELS)
    legacy = evaluate(cases, a["y"], roster, old, LEVELS)
    ref = pd.read_csv(HIERARCHY / "scores.csv")
    ref = ref[(ref.model == "chronos") & (ref.arm == "temperature") & (ref.method == "empirical")]
    names = ["half_hour", "daily_peak"]
    np.testing.assert_allclose(
        np.nanmean(legacy, axis=0).mean(0)[:, :3],
        ref.set_index("target").loc[names, ["crps", "coverage80", "width80"]],
        rtol=2e-6,
    )
    short = evaluate(cases, a["y"], roster, native[..., idx], LEVELS)
    full = evaluate(cases, a["y"], roster, native, levels)
    stats = bootstrap(np.isfinite(legacy[:, :, 0, 0]))
    rows = []
    for mode, values in [
        ("archived13", legacy),
        ("replay13", short),
        ("native103", full),
        ("native103_minus_replay13", full - short),
    ]:
        for i, target in enumerate(names):
            row = dict(source=mode, target=target, trusts=12, days=1924)
            for k, key in enumerate(("crps", "coverage80", "width80", "mae")):
                estimate = stats(values[:, :, i, k])
                row.update(
                    {
                        key: estimate["estimate"],
                        key + "_lo": estimate["lo"],
                        key + "_hi": estimate["hi"],
                    }
                )
            rows.append(row)
    result = pd.DataFrame(rows)
    print(
        result[["source", "target", "crps", "coverage80", "width80", "mae"]].to_string(index=False)
    )
    result.to_csv(OUT / "native/trusts.csv", index=False)


if __name__ == "__main__":
    main()

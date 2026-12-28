"""ERCOT mechanism check with an independent, pairwise CRPS computation."""

from compare import HERE, KEY, PRESERVED, configure, load, repair
from socc import apply, shuffle, solve

# isort: split
import numpy as np
import pandas as pd

TASK = "ercot_1H"


def stats(name, h, y, weights=None):
    if weights is None:
        weights = np.ones(h.shape[1]) / h.shape[1]
    obs = np.abs(np.diff(y, axis=1))
    diff = np.abs(np.diff(h, axis=2))
    peak = diff.max(2)
    crps = np.abs(peak - obs.max(1)[:, None]) @ weights - 0.5 * np.einsum(
        "j,ijk,k->i", weights, np.abs(peak[:, :, None] - peak[:, None, :]), weights
    )
    mean = np.einsum("ijk,j->ik", diff, weights)
    return dict(
        method=name,
        ramp_crps=100 * crps.mean(),
        mean_abs_change=100 * mean.mean(),
        mean_max_change=100 * (peak @ weights).mean(),
        lag_one_variogram=100 * ((mean - obs) ** 2).mean(),
    )


def main():
    (meta, h, y), (test, z, actual) = load(TASK)
    assert np.ptp(test.j.value_counts().to_numpy()) == 0
    arrs = {"shuffle": np.empty_like(z), "static": np.empty_like(z), "adjacent": np.empty_like(z)}
    # Instantiate exactly the same random streams used by compare.search_all.
    # A second seed is run for the main SOCC reference without reading the first forecast.
    for seed in (413, 1709):
        rng = np.random.default_rng(seed)
        if seed == 1709:
            arrs["second_seed"] = np.empty_like(z)
        for j in np.unique(test.j):
            train = np.flatnonzero(meta.j.to_numpy() == j)
            score = np.flatnonzero(test.j.to_numpy() == j)
            ranks = shuffle(y[train[-28:]])
            sorted_y = np.sort(z[score], axis=1)
            if seed == 413:
                arrs["shuffle"][score] = apply(sorted_y, ranks)
                rng_backup = np.random.default_rng()
                rng_backup.bit_generator.state = rng.bit_generator.state
                alt, *_ = solve(
                    np.sort(h[train], axis=1), y[train], ranks, rng_backup, 50000, True, True
                )
                arrs["adjacent"][score] = apply(sorted_y, alt)
            fit, *_ = solve(np.sort(h[train], axis=1), y[train], ranks, rng, 50000, True)
            arrs["static" if seed == 413 else "second_seed"][score] = apply(sorted_y, fit)
            for _ in score:
                for high in (168, 28, 27):
                    rng.integers(0, high, 100)
    rows = [stats("observed", actual[:, None], actual), stats("history", z, actual)]
    rows.extend(stats(k, v, actual) for k, v in arrs.items())
    wt = pd.read_csv(PRESERVED / f"{TASK}_chronos_weights.csv").query(
        'power==0.20 and method=="joint_fit"'
    )
    w = np.repeat(wt[list(KEY)].to_numpy().ravel(), 28) / 28
    parts = []
    for lo in range(0, len(z), 96):
        q = np.concatenate(list(repair.laws(z[lo : lo + 96], 0.2, lo + 1709)), axis=1)
        parts.append(q)
    rows.append(stats("joint_fit", np.concatenate(parts), actual, w))
    df = pd.DataFrame(rows)
    scores = (
        pd.read_csv(HERE / (TASK + "_comparisons.csv"))
        .query('metric=="ramp" and ref=="history"')
        .set_index("method")
    )
    for row in df.itertuples():
        if row.method in scores.index:
            np.testing.assert_allclose(
                row.ramp_crps, scores.loc[row.method, "mean"], atol=1.0e-10, rtol=0.0
            )
    print(df.round(5).to_string(index=False), flush=True)
    df.to_csv(HERE / "ercot_mechanism.csv", index=False)


if __name__ == "__main__":
    configure()
    main()

"""Public CPU screen of forecasting after refreshing a fixed subset of sensors.

Run with Python, NumPy and pyarrow. No downloads or private inputs. Point the
optional --root to a local autogluon/fev_datasets snapshot.
All sensors have 2 stale intervals at each issue, selected sensors give the
two fresh observations. Predict the next single interval across the panel.
An independently drawn fixed fifth of sensors never supplies a fresh reading
except in the all-fresh/own-fresh references. Their labels and stale values
are available for fitting like those of any other sensor. This common subset
gives every policy the SAME unqueried evaluation set. Spatial transfer to
totally new sites and latency of actual reporting are outside this screen.
"""

import argparse
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

REVISION = "d3e7e720f4158eab03ebcb021f1cce779cd92acc"
ROOT = Path.home() / ".cache/huggingface/hub/datasets--autogluon--fev_datasets/snapshots" / REVISION
# training ends and test starts are exclusive/inclusive respectively
PANELS = {
    "seattle": ("LOOP_SEATTLE/5T", 3, 96, "2015-07-01", "2015-09-01", "2016-01-01"),
    "m_dense": ("M_DENSE/1H", 1, 24, "2019-01-01", "2019-04-01", "2020-01-01"),
    "entsoe": ("entsoe/1H", 1, 24, "2017-01-01", "2018-01-01", "2019-01-01"),
    "gfc12": ("proenfo_gfc12", 1, 24, "2007-01-01", "2008-01-01", "2008-07-01"),
}


def read(root, config):
    panel, stride, day, val, test, end = config
    table = pq.read_table(
        next((root / panel).glob("*.parquet")), columns=["timestamp", "target"], use_threads=False
    )
    stamps = table["timestamp"].to_numpy()
    dates = stamps[0]
    assert all(np.array_equal(dates, s) for s in stamps)
    assert np.all(np.diff(dates) == np.timedelta64(1440 // (day * stride), "m"))
    values = np.stack(table["target"].to_numpy()).astype(float).T
    assert np.isfinite(values).all()
    if panel == "proenfo_gfc12":
        # Same eight-zone subset as the existing library comparison. Zones
        # 03 and 07 track rescaled 02, while 06 is also very close to 02.
        values = values[:, [0, 1, 3, 4, 7, 8, 9, 10]]
    values = values.reshape(-1, stride, values.shape[1]).mean(axis=1)
    dates = dates[::stride]
    values = values[dates < np.datetime64(end)]
    dates = dates[: len(values)]
    n0, n1 = dates.searchsorted(np.array([val, test], dtype="datetime64[D]"))
    scale = values[: n0 - 2].std(axis=0)
    assert (scale > 0).all()
    values = (values - values[: n0 - 2].mean(axis=0)) / scale
    t = np.arange(day * 7, len(values))
    # Every input feature is indexed relative to the beginning of the target
    # interval. t-3 was the last all-sensor reading, finished two bins earlier.
    harmonics = [
        2 * np.pi * t * h / period
        for period, k in [(day, 6), (7 * day, 3)]
        for h in range(1, k + 1)
    ]
    clock = np.column_stack([np.sin(harmonics).T, np.cos(harmonics).T])
    stale = np.column_stack([values[t - lag] for lag in (3, 4, day, 7 * day)] + [clock])
    fresh = np.stack([values[t - 2], values[t - 1]], axis=2).reshape(len(t), -1)
    # End training and validation two bins early. All labels used to fit or
    # tune are known at the first next-phase issue, even for stale sensors.
    train = t < n0 - 2
    valid = (t >= n0) & (t < n1 - 2)
    hold = t >= n1
    arrays = [stale, fresh, values[t]]
    for matrix in arrays:
        matrix -= matrix[train].mean(axis=0)
    return arrays, train, valid, hold


def residuals(arrays, train, lam):
    """Schur complement for exact ridge fits with any chosen set of fresh blocks."""
    x, z, y = arrays
    n = train.sum()
    design = x[train]
    rhs = np.column_stack([z[train], y[train]])
    beta = np.linalg.solve(design.T @ design + n * lam * np.eye(x.shape[1]), design.T @ rhs)
    err = np.column_stack([z, y]) - x @ beta
    f, r = err[:, : z.shape[1]], err[:, z.shape[1] :]
    cross = z[train].T @ err[train] / n
    c = cross[:, : z.shape[1]] + lam * np.eye(z.shape[1])
    b = cross[:, z.shape[1] :]
    return c, b, f, r


def greedy(c, b, candidates, k):
    """Greedy reduction of penalised training loss over ALL targets, two rows at a time."""
    c, b = c.copy(), b.copy()
    selected = []
    cols = np.arange(len(c)).reshape(-1, 2)
    allowed = np.zeros(len(cols), bool)
    allowed[candidates] = True
    for _ in range(k):
        ids = np.flatnonzero(allowed)
        blocks = cols[ids]
        co = c[blocks[:, :, None], blocks[:, None, :]]
        rhs = b[blocks]
        gain = (rhs * np.linalg.solve(co, rhs)).sum(axis=(1, 2))
        j = ids[gain.argmax()]
        selected.append(j)
        allowed[j] = False
        a = cols[j]
        change = np.linalg.solve(c[np.ix_(a, a)], c[a]).T
        c -= change @ c[a]
        b -= change @ b[a]
    return np.array(selected)


def errors(model, rows, selected):
    c, b, f, r = model
    i = np.arange(len(c)).reshape(-1, 2)[selected].ravel()
    beta = np.linalg.solve(c[np.ix_(i, i)], b[i])
    return r[rows] - f[rows][:, i] @ beta


def own_errors(model, rows):
    """Give each target only its own fresh block plus the common stale panel."""
    c, b, f, r = model
    result = r[rows].copy()
    fr = f[rows]
    for j in range(result.shape[1]):
        block = slice(2 * j, 2 * j + 2)
        result[:, j] -= fr[:, block] @ np.linalg.solve(c[block, block], b[block, j])
    return result


def compare(name, args):
    config = PANELS[name]
    arrays, train, valid, hold = read(args.root, config)
    p = arrays[-1].shape[1]
    sensors = np.arange(p)
    rng = np.random.default_rng(args.seed)
    fixed = np.sort(rng.choice(p, max(1, round(0.2 * p)), replace=False))
    pool = np.setdiff1d(sensors, fixed)
    budgets = sorted(set([1, round(0.05 * p), round(0.1 * p), round(0.25 * p)]) - {0})
    budgets = [k for k in budgets if k <= len(pool)]
    print(
        f"\n{name}  n={p}, common unqueried={len(fixed)}, train/validate/test={train.sum()}/{valid.sum()}/{hold.sum()}"
    )
    # Identical ridge regularisation for all policies. Validation trades off
    # stale and all-fresh endpoints symmetrically. No algorithm is refitted.
    best = np.inf
    for lam in (0.001, 0.01, 0.1, 1.0, 10.0):
        fit = residuals(arrays, train, lam)
        val = np.mean(fit[3][valid] ** 2) + np.mean(errors(fit, valid, sensors) ** 2)
        if val < best:
            best, best_lam, model = val, lam, fit
    chosen = greedy(model[0], model[1], pool, max(budgets))
    # Verify the residual solution against a direct least-squares fit.
    x, z, y = arrays
    sample = chosen[:1]
    design = np.column_stack([x, z[:, [2 * sample[0], 2 * sample[0] + 1]]])
    tr = design[train]
    beta = np.linalg.solve(tr.T @ tr + len(tr) * best_lam * np.eye(tr.shape[1]), tr.T @ y[train])
    np.testing.assert_allclose(
        errors(model, valid, sample), y[valid] - design[valid] @ beta, atol=1e-8
    )
    base = model[3][hold] ** 2
    full = errors(model, hold, sensors) ** 2
    own = own_errors(model, hold) ** 2
    all_peers = errors(model, hold, pool) ** 2
    print(
        f"ridge={best_lam:g}  stale/own fresh/full fresh MSE, all: "
        f"{base.mean():.6f} {own.mean():.6f} {full.mean():.6f}"
    )
    print(
        "MSE on common unqueried, stale/own fresh/all fresh/all eligible peers: "
        + " ".join(f"{e[:, fixed].mean():.6f}" for e in [base, own, full, all_peers])
    )
    permutations = [rng.permutation(pool) for _ in range(args.random)]
    week = np.arange(len(base)) // (7 * config[2])
    nweek = week[-1] + 1
    weights = rng.multinomial(nweek, np.ones(nweek) / nweek, size=1999)

    def gain(e, ref):
        return 100 * (1 - e.mean() / ref.mean())

    def ci(e, ref):
        def sums(a):
            return np.bincount(week, weights=a.mean(axis=1))

        lo, hi = np.percentile(100 * (1 - (weights @ sums(e)) / (weights @ sums(ref))), [2.5, 97.5])
        return f"{gain(e, ref):.2f}[{lo:.2f},{hi:.2f}]"

    def gap(e, target):
        return (
            100
            * (base[:, target].mean() - e[:, target].mean())
            / (base[:, target].mean() - full[:, target].mean())
        )

    print(
        "k | all: greedy %, random %, queried-own-only %, full gap closed % | "
        "common unqueried: greedy vs stale %[95%], random vs stale %, greedy vs random %[95%], "
        "greedy gap %, random gap % | all nonselected under greedy vs stale %, gap %"
    )
    for k in budgets:
        selected = chosen[:k]
        rest = np.setdiff1d(sensors, selected)
        e = errors(model, hold, selected) ** 2
        random = np.zeros_like(base)
        for perm in permutations:
            random += errors(model, hold, perm[:k]) ** 2 / len(permutations)
        self_only = base.copy()
        self_only[:, selected] = own[:, selected]
        print(
            f"{k:3} | {gain(e, base):6.2f} {gain(random, base):6.2f} {gain(self_only, base):6.2f} {gap(e, sensors):6.2f} | "
            f"{ci(e[:, fixed], base[:, fixed])} {gain(random[:, fixed], base[:, fixed]):6.2f} "
            f"{ci(e[:, fixed], random[:, fixed])} {gap(e, fixed):6.2f} {gap(random, fixed):6.2f} | "
            f"{gain(e[:, rest], base[:, rest]):6.2f} {gap(e, rest):6.2f}",
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--panels", nargs="+", choices=list(PANELS), default=list(PANELS))
    cli.add_argument("--random", type=int, default=32, help="number of random static permutations")
    cli.add_argument("--seed", type=int, default=20261225)
    args = cli.parse_args()
    for name in args.panels:
        compare(name, args)

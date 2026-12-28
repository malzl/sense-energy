"""Public numerical checks and sensitivity to the random subset of profiles."""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from zlib import crc32

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from profiles import HISTORY, ROOT, SERIES, SOURCE, crps, data, results, select_whole, values


def reference(x, y, m):
    """Expected empirical CRPS after drawing m of n trajectories uniformly without replacement."""
    n = x.shape[1]
    d = 0.5 * np.abs(x[:, :, None] - x[:, None]).mean((1, 2))
    return np.abs(x - y[:, None]).mean(axis=1) - d + d * (n - m) / (m * (n - 1))


def verify():
    tab = pq.read_table(
        SOURCE / "jena_weather/10T", columns=["target_0", "target_1", "target_2"], use_threads=False
    )
    p, t, potential = [
        tab[name][0].values.to_numpy(zero_copy_only=False).astype(float)
        for name in tab.schema.names
    ]
    residual = (t + 273.15) * (1000 / p) ** 0.286 - potential
    print(
        np.sum(np.isfinite(residual)),
        "complete rows, maximum temperature error",
        np.nanmax(np.abs(residual)),
        flush=True,
    )
    assert np.nanmax(np.abs(residual)) < 0.021
    rng = np.random.default_rng(108)
    x = rng.normal(size=(11, 6))
    y = rng.normal(size=11)
    for m in (1, 2, 4, 6):
        actual = np.stack(
            [crps(x[:, a, None], y[:, None])[:, 0] for a in combinations(range(6), m)]
        ).mean(0)
        np.testing.assert_allclose(actual, reference(x, y, m), atol=1.0e-12)
    z = pd.read_csv(ROOT / "raw.csv")
    assert len(z) == 9 * 5 * 4 * 8
    for series, g in z.groupby("series"):
        for (m, N), h in g.groupby(["m", "N"]):
            t = h.set_index("method")
            np.testing.assert_allclose(t.loc[["rank", "pairs"], "level"], t.loc["rank", "level"])
            assert (t.level_excess >= t.loc["rank", "level_excess"] - 1e-8).all()
        for (m, method), h in g[g.method.isin(["native", "rank", "ecc"])].groupby(["m", "method"]):
            np.testing.assert_allclose(h.drift, h.drift.mean())
            np.testing.assert_allclose(h.drift_excess, h.drift_excess.mean())
    meta, x, y, idx, _ = data(SERIES[0])
    x = x[:4]
    y = y[:4]
    idx = idx[:4]
    whole = select_whole(x)
    for m in (4, 8, 16, 32):
        paths = values(x, y, idx, whole, m)

        def quantiles(prob):
            return np.quantile(x, prob, axis=1, method="averaged_inverted_cdf").swapaxes(0, 1)

        np.testing.assert_allclose(
            np.sort(paths["rank"], axis=1), quantiles((np.arange(m) + 0.5) / m)
        )
        np.testing.assert_allclose(
            np.sort(paths["ecc"], axis=1), quantiles(np.arange(1, m + 1) / (m + 1))
        )
        bounds = quantiles(np.arange(m + 1) / m)
        sorted_values = np.sort(paths["relax"], axis=1)
        np.testing.assert_array_equal(
            sorted_values, sorted_values.clip(bounds[:, :-1], bounds[:, 1:])
        )
        w = paths["relax"]
        test = results(w, x, y)
        pair = lambda v, g: np.abs(v[:, :, None, :] - g[:, None, :, :]).mean((1, 2, 3))
        loss = pair(w, x) - 0.5 * pair(x, x) - 0.5 * pair(w, w)
        np.testing.assert_allclose(loss, test["level_excess"], atol=1.0e-9)
    print("Numerical checks passed", flush=True)


def score(spec):
    meta, x, y, _, days = data(spec)
    m = 8
    rows = []
    for N in [4, 12, 24, 48, meta["native"]]:
        every = meta["native"] // N
        h = x[..., ::every].copy()
        t = y[..., ::every].copy()
        whole = select_whole(h)
        r = lambda a: np.max(np.abs(np.diff(a, axis=-1)), axis=-1) * N
        rate_obj = r(t)
        exact = reference(r(h), rate_obj, m)
        alt = []
        for j in range(10):
            sub = np.random.default_rng(crc32(meta["series"].encode()) + j).permuted(
                np.broadcast_to(np.arange(HISTORY), h.shape[:2]), axis=1
            )
            paths = values(h, t, sub, whole, m)
            out = {k: crps(r(v)[:, :, None], rate_obj[:, None])[:, 0] for k, v in paths.items()}
            out["random_expectation"] = exact
            out["archive"] = crps(r(h)[:, :, None], rate_obj[:, None])[:, 0]
            alt.append(pd.DataFrame(out))
        combined = pd.concat(alt).groupby(level=0).mean()
        combined["date"] = days
        combined["N"] = N
        combined["series"] = meta["series"]
        combined["task"] = meta["task"]
        rows.append(combined)
    print(meta["series"], "completed", flush=True)
    return rows


def sensitivity():
    with ThreadPoolExecutor(max_workers=2) as pool:
        out = pd.concat([a for rows in pool.map(score, SERIES) for a in rows])
    methods = out.columns[:-4].tolist()
    results = []
    for (task, N), f in out.groupby(["task", "N"]):
        y = f[methods].values
        mean = y.mean(0)
        # Within-group calendar block variation, without treating turbines as independent.
        groups = pd.factorize((f.date - f.date.min()).dt.days // 14)[0]
        weights = np.random.default_rng(9841).exponential(size=(2999, groups.max() + 1))[:, groups]
        avg = weights @ y / weights.sum(1, keepdims=True)
        for ref in ["native", "random_expectation", "rank", "pairs", "filter", "ecc", "whole"]:
            k = methods.index(ref)
            lo, hi = np.quantile(100 * (1 - avg / avg[:, k, None]), [0.025, 0.975], axis=0)
            for i, name in enumerate(methods):
                results.append(
                    dict(
                        task=task,
                        N=N,
                        cases=len(f),
                        blocks=groups.max() + 1,
                        m=8,
                        seeds=10,
                        method=name,
                        ref=ref,
                        gain=100 * (1 - mean[i] / mean[k]),
                        lo=lo[i],
                        hi=hi[i],
                    )
                )
    d = pd.DataFrame(results)
    d.to_csv(ROOT / "repeats.csv", index=False, float_format="%.8g")
    print(
        d[(d.N >= 96) & (d.ref == "random_expectation")]
        .pivot(index="task", columns="method", values="gain")
        .round(1)
    )


if __name__ == "__main__":
    verify()
    sensitivity()

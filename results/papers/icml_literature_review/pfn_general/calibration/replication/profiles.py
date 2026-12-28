"""Fixed elapsed duration, nested time grids, changing ensemble sizes.
Use public data only. No official benchmark scores. Run from this directory.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

ROOT = Path(__file__).parent.resolve()
sys.path[:0] = [str(ROOT.parent), str(ROOT.parents[1])]
from combine_paths import assign, crps, exact
from fresh import SOURCE
from intervals import project, relax
from optimality.certificate import pairwise

COUNT = 100
HISTORY = 64
SERIES = [
    ("Jena0", "jena_weather/10T", "target_0", 0, 144),
    ("Jena1", "jena_weather/10T", "target_1", 0, 144),
    ("ETT", "ETT/15T", "OT", 0, 96),
    ("ETT", "ETT/15T", "OT", 1, 96),
    ("solar", "solar_with_weather/15T", "target", 0, 96),
    *[
        ("KDD", "kdd_cup_2022/10T", "Patv", k, 144) for k in [0, 74, 124, 39]
    ],  # turbine ids 1,45,90,134
]


def data(spec):
    task, dataset, col, ix, N = spec
    table = pq.read_table(SOURCE / dataset, columns=["id", "timestamp", col], use_threads=False)
    ident = str(table["id"][ix].as_py())
    name = task + "_" + ident
    values = table[col][ix].values.to_numpy(zero_copy_only=False).astype(float)
    times = table["timestamp"][ix].values.to_numpy(zero_copy_only=False)
    dt = np.timedelta64(1440 // N, "m")
    assert (np.diff(times) == dt).all()
    noon = np.where(times - times.astype("datetime64[D]") == np.timedelta64(12, "h"))[0]
    assert (np.diff(noon) == N).all()
    labels = noon[noon + N < len(values)]
    z = values[labels[:, None] + np.arange(N + 1)]
    ok = np.isfinite(z).all(1)
    z = z[ok]
    labels = labels[ok]
    # Forecast starts at noon. Donor endpoint must strictly precede start.
    case = np.flatnonzero(np.searchsorted(labels + N, labels, side="left") >= HISTORY)[-COUNT:]
    assert len(case) == COUNT, (name, len(case))
    indices = np.searchsorted(labels + N, labels[case], side="left")[:, None] + np.arange(
        -HISTORY, 0
    )
    assert (labels[indices] + N < labels[case, None]).all()
    dates = times[labels[case]].astype("datetime64[D]")
    seed = crc32(name.encode())
    idx = np.random.default_rng(seed).permuted(
        np.broadcast_to(np.arange(HISTORY), indices.shape), axis=1
    )
    x = z[indices]
    y = z[case]
    meta = dict(
        task=task,
        series=name,
        dataset=dataset,
        col=col,
        idx=ix,
        native=N,
        valid_profiles=len(z),
        cases=len(case),
        first=str(dates[0]),
        last=str(dates[-1]),
    )
    return meta, x, y, idx, dates


def select_whole(x):
    """Greedy reduction of squared discrepancy of the marginal CDFs."""
    b, n, t = x.shape
    d = np.stack([cdist(row, row, metric="cityblock") for row in x])
    c = d.mean(axis=-1)
    total = np.zeros_like(c)
    chosen = np.zeros_like(c, dtype=bool)
    ids = np.zeros((b, n), dtype=int)
    for k in range(n):
        best = (np.where(chosen, np.inf, c - total / (k + 1))).argmin(1)
        chosen[np.arange(b), best] = True
        total += d[np.arange(b), best, :]
        ids[:, k] = best
    assert chosen.all()
    return ids


def values(x, y, sub, whole, m):
    src = np.take_along_axis(x, sub[:, :m, None], axis=1)
    selected = np.take_along_axis(x, whole[:, :m, None], axis=1)
    assert HISTORY % (2 * m) == 0
    z = np.sort(x, axis=1)
    k = HISTORY // (2 * m)
    # Empirical quantiles, midpoint of the two order statistics at a boundary.
    cuts = (z[:, k::k] + z[:, k - 1 : -1 : k]) / 2
    mid = cuts[:, ::2]
    edges = np.concatenate([z[:, 0:1], cuts[:, 1::2], z[:, -1:]], axis=1)
    lo = edges[:, :-1]
    hi = edges[:, 1:]
    rank = assign(src, mid)
    # Equidistant probability levels of ECC-Q. Since m+1 and HISTORY are
    # coprime, no probability falls on an order-statistic boundary.
    j = np.arange(1, m + 1) * HISTORY
    assert np.all(j % (m + 1) > 0)
    ecc = assign(src, z[:, j // (m + 1)])
    fixed = pairwise(src, exact(src, mid), lam=4, sweeps=2)
    methods = {
        "native": src,
        "rank": rank,
        "pairs": fixed,
        "relax": relax(src, fixed, lo, hi),
        "project": project(src, lo, hi),
        "filter": src + gaussian_filter1d(rank - src, 1.5, axis=-1),
        "whole": selected,
        "ecc": ecc,
    }
    return methods


def score(a, v, tr):
    return crps(a[:, :, None], v[:, None])[:, 0], (
        np.abs(a[:, :, None] - tr[:, None]).mean((1, 2))
        - 0.5 * np.abs(a[:, :, None] - a[:, None]).mean((1, 2))
        - 0.5 * np.abs(tr[:, :, None] - tr[:, None]).mean((1, 2))
    )


def results(v, x, y):
    # The rate is expressed per day, so units are consistent across time grids.
    N = v.shape[-1] - 1
    r = lambda z: np.abs(np.diff(z, axis=-1)).max(-1) * N
    d = lambda z: np.abs(z[..., -1] - z[..., 0])
    rate, excess = score(r(v), r(y), r(x))
    drift, ed = score(d(v), d(y), d(x))
    # Uniform empirical CDF: one-dimensional energy by linear sums.
    a, b = v.shape[1], x.shape[1]

    def half(z):
        k = z.shape[1]
        w = (2 * np.arange(k) + 1 - k) / k**2
        return np.sort(z, axis=1).mean(-1) @ w

    cm = (
        (((a + b) ** 2) * half(np.concatenate([v, x], axis=1)) - a * a * half(v) - b * b * half(x))
        / (a * b)
        - half(v)
        - half(x)
    )
    assert np.min(cm) > -1.0e-7 and np.min(excess) > -1.0e-7 and np.min(ed) > -1.0e-7
    return dict(
        level=crps(v, y).mean(1),
        rate=rate,
        drift=drift,
        rate_excess=excess,
        drift_excess=ed,
        level_excess=cm,
        predict=r(v).mean(1),
        truth=r(y),
        source=r(x).mean(1),
    )


def run(spec):
    meta, x, y, idx, dates = data(spec)
    rows = []
    for N in [4, 12, 24, 48, meta["native"]]:
        step = meta["native"] // N
        src = x[..., ::step].copy()
        true = y[..., ::step].copy()
        assert src.shape[-1] == N + 1
        whole = select_whole(src)
        for m in (4, 8, 16, 32):
            paths = values(src, true, idx, whole, m)
            for name, v in paths.items():
                scores = results(v, src, true)
                rows.append(
                    dict(
                        task=meta["task"],
                        series=meta["series"],
                        N=N,
                        native=meta["native"],
                        m=m,
                        method=name,
                        **{k: p.mean() for k, p in scores.items()},
                    )
                )
    print(meta, flush=True)
    print(
        summarise(pd.DataFrame(rows))
        .query("m==8")
        .pivot(index="N", columns="method", values="rate_gain")
        .round(1)
        .to_string(),
        flush=True,
    )
    return rows, meta


def summarise(df):
    fields = "level rate drift rate_excess drift_excess level_excess predict truth source".split()
    out = []
    for (task, m, N), g in df.groupby(["task", "m", "N"]):
        tab = g.groupby("method")[fields].mean()
        for k, r in tab.iterrows():
            out.append(
                dict(
                    task=task,
                    m=m,
                    N=N,
                    method=k,
                    **{
                        name + "_gain": 100 * (1 - r[name] / tab.loc["native", name])
                        for name in fields[:6]
                    },
                    bias=100 * (r.predict / r.truth - 1),
                    source_bias=100 * (r.predict / r.source - 1),
                    **{
                        f"rate_vs_{key}": 100 * (1 - r.rate / tab.loc[key, "rate"])
                        for key in ["rank", "pairs", "filter", "whole", "ecc"]
                    },
                    **{
                        f"excess_vs_{key}": 100 * (1 - r.rate_excess / tab.loc[key, "rate_excess"])
                        for key in ["rank", "pairs", "filter", "whole"]
                    },
                )
            )
    return pd.DataFrame(out)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        out = list(pool.map(run, SERIES))
    df = pd.DataFrame([r for rows, _ in out for r in rows])
    pd.DataFrame([meta for _, meta in out]).to_csv(ROOT / "sources.csv", index=False)
    df.to_csv(ROOT / "raw.csv", index=False, float_format="%.10g")
    tab = summarise(df)
    tab.to_csv(ROOT / "results.csv", index=False, float_format="%.8g")
    for col in ["rate_gain", "rate_excess_gain", "bias"]:
        print(
            tab[tab.m == 8]
            .pivot(index=["task", "N"], columns="method", values=col)
            .round(2)
            .to_string(),
            flush=True,
        )

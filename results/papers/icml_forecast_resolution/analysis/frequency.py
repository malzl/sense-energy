"""Fixed duration, different sampling frequencies, identical historical data at each grid."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from bands import revise, roots
from operations import HERE
from replication import profiles


def empirical(x, m, idx, extended=True):
    v = np.take_along_axis(x, idx[:, :m, None], axis=1)
    z = np.sort(x, axis=1)
    n = z.shape[1]
    k = n // (2 * m)
    assert 2 * m * k == n
    middle = (z[:, k::k] + z[:, k - 1 : -1 : k]) / 2
    edges = np.concatenate((z[:, :1], middle[:, 1::2], z[:, -1:]), axis=1)
    a, b = roots(m)
    lo = z[:, np.ceil(a * n - 1.0e-12).astype(int) - 1]
    hi = z[:, np.floor(b * n + 1.0e-12).astype(int)]
    ecc = z[:, np.arange(1, m + 1) * n // (m + 1)]
    return revise(v, middle[:, ::2], ecc, edges[:, :-1], edges[:, 1:], lo, hi, extended)


def compute(spec):
    meta, x, y, idx, dates = profiles.data(spec)
    rows = []
    for N in [4, 12, 24, 48, meta["native"]]:
        every = meta["native"] // N
        source = x[..., ::every].copy()
        target = y[..., ::every].copy()
        whole = profiles.select_whole(source)
        for m in (4, 8, 16, 32):
            paths = empirical(source, m, idx, extended=m == 8)
            paths["whole"] = np.take_along_axis(source, whole[:, :m, None], axis=1)
            paths["all"] = source
            for key, v in paths.items():
                scores = profiles.results(v, source, target)
                rows.append(
                    dict(
                        group=meta["task"],
                        series=meta["series"],
                        N=N,
                        native=meta["native"],
                        m=m,
                        method=key,
                        **{k: p.mean() for k, p in scores.items()},
                    )
                )
    return rows


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as executor:
        rows = [r for group in executor.map(compute, profiles.SERIES) for r in group]
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "frequency.csv", index=False, float_format="%.10g")
    for k in ["level", "rate", "drift"]:
        table = (
            df[(df.m == 8) & (df.N == df.native)].groupby(["group", "method"])[k].mean().unstack()
        )
        print((table.div(table["native"], axis=0)).round(3).to_string())

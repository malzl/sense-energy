"""Reproduce the fixed duration experiment from the public Parquet files.

Set FEV_DATA to the root of the fev_datasets snapshot given in Appendix E.
No network access or precomputed forecasts are required. No arrays are written.
"""

import os
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from interval_assignment import from_grid
from scipy.spatial.distance import cdist

ROOT = Path(os.environ["FEV_DATA"])
SCORES = Path(__file__).resolve().parents[1] / "analysis"
SERIES = [
    ("Jena0", "jena_weather/10T", "target_0", 0, 144),
    ("Jena1", "jena_weather/10T", "target_1", 0, 144),
    ("solar", "solar_with_weather/15T", "target", 0, 96),
]
SERIES.extend(("ETT", "ETT/15T", "OT", j, 96) for j in (0, 1))
SERIES.extend(("KDD", "kdd_cup_2022/10T", "Patv", j, 144) for j in (0, 74, 124, 39))


def load(spec):
    key, folder, column, index, n = spec
    table = pq.read_table(ROOT / folder, columns=["id", "timestamp", column], use_threads=False)
    label = key + "_" + str(table["id"][index].as_py())
    values = table[column][index].values.to_numpy(zero_copy_only=False).astype(float)
    times = table["timestamp"][index].values.to_numpy(zero_copy_only=False)
    assert np.all(np.diff(times) == np.timedelta64(1440 // n, "m"))
    starts = np.where(
        (times - times.astype("datetime64[D]") == np.timedelta64(12, "h"))
        & (np.arange(len(times)) + n < len(times))
    )[0]
    profiles = values[starts[:, None] + np.arange(n + 1)]
    ok = np.isfinite(profiles).all(1)
    profiles, starts = profiles[ok], starts[ok]
    last = np.searchsorted(starts + n, starts, side="left")
    target = np.where(last >= 64)[0][-100:]
    assert len(target) == 100
    donors = last[target, None] + np.arange(-64, 0)
    assert np.all(starts[donors] + n < starts[target, None])
    return label, profiles[donors], profiles[target]


def whole(x, m):
    result = []
    for mat in x:
        d = cdist(mat, mat, "cityblock")
        cost = d.mean(1)
        chosen = []
        for j in range(m):
            k = np.argmin(cost - d[:, chosen].sum(1) / (j + 1))
            cost[k] = np.inf
            chosen.append(k)
        result.append(mat[chosen])
    return np.stack(result)


def rate(x):
    return np.max(np.abs(np.diff(x, axis=-1)), axis=-1) * (x.shape[-1] - 1)


def crps(x, y, subset=None):
    k = x.shape[1]
    absolute = np.abs(x - y[:, None]).mean(1)
    spread = np.sort(x, axis=1) @ ((2 * np.arange(k) + 1 - k) / k**2)
    if subset is not None:
        spread = spread * k * (subset - 1) / (subset * (k - 1))
    return np.mean(absolute - spread)


def run(spec, m):
    group, _, _, _, n = spec
    label, history, obs = load(spec)
    rows = []
    for freq in [4, 12, 24, 48, n] if m == 8 else [n]:
        x = history[..., :: n // freq]
        y = rate(obs[..., :: n // freq])
        grid = np.quantile(
            x, np.linspace(0, 1, 2 * m + 1), axis=1, method="averaged_inverted_cdf"
        ).transpose(1, 0, 2)
        fixed = np.quantile(
            x, np.arange(1, m + 1) / (m + 1), axis=1, method="inverted_cdf"
        ).transpose(1, 0, 2)
        base = crps(rate(x), y, m)
        scores = {
            "random": base,
            "whole": crps(rate(whole(x, m)), y),
            "ecc": 0.0,
            "interval_envelope": 0.0,
        }
        for seed in range(10):
            rng = np.random.default_rng(crc32(label.encode()) + seed)
            chosen = rng.permuted(np.broadcast_to(np.arange(64), x.shape[:2]), axis=1)[:, :m]
            raw = np.take_along_axis(x, chosen[..., None], axis=1)
            ranks = raw.argsort(1, kind="stable").argsort(1)
            matched = np.take_along_axis(fixed, ranks, axis=1)
            forecast = from_grid(raw, grid[:, 1::2], grid[:, ::2])
            scores["ecc"] += crps(rate(matched), y) / 10
            scores["interval_envelope"] += crps(rate(forecast), y) / 10
        rows.extend(dict(group=group, N=freq, method=a, value=b) for a, b in scores.items())
    print("Checked series", label, "at size", m, flush=True)
    return rows


def reproduce(m):
    frame = pd.DataFrame([row for spec in SERIES for row in run(spec, m)])
    keys = ["group", "N", "method"]
    calc = frame.groupby(keys, as_index=False).value.mean()
    source = pd.read_csv(SCORES / ("repeats.csv" if m == 8 else f"repeats{m}.csv")).query(
        "ref=='random' and metric=='rate'"
    )
    joined = calc.merge(source, on=keys, validate="1:1")
    assert len(joined) == len(calc)
    np.testing.assert_allclose(joined["value"], joined["mean"], rtol=1.0e-7, atol=1.0e-8)
    print("Reproduced", len(joined), "mean scores for", m, "paths.")


if __name__ == "__main__":
    for m in (8, 16, 32):
        reproduce(m)

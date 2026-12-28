"""Temporal reconciliation tasks on fresh public fev-bench contexts.

The window definitions come from the cached public fev-bench tasks.yaml.
Source: https://raw.githubusercontent.com/autogluon/fev/refs/tags/v0.10.0/benchmarks/fev_bench/tasks.yaml
Dataset: https://huggingface.co/datasets/autogluon/fev_datasets
Each label column is a separate series. Short horizons, no covariates, and
subsampling make this a custom forecast experiment. No arrays are written.
"""

import os
from pathlib import Path
from typing import NamedTuple
from zlib import crc32

import numpy as np
import pyarrow.parquet as pq

REVISION = "d3e7e720f4158eab03ebcb021f1cce779cd92acc"
HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
SOURCE = HUB / "datasets--autogluon--fev_datasets" / "snapshots" / REVISION


class Task(NamedTuple):
    name: str
    family: str
    horizon: int
    windows: int
    period: int
    h: int
    length: int
    labels: tuple[str, ...] = ("target",)
    cutoff: str = ""


def channels(k):
    return tuple(f"target_{i}" for i in range(k))


TASKS = (
    Task("proenfo_gfc12", "proenfo", 168, 10, 24, 24, 960),
    Task("proenfo_gfc14", "proenfo", 168, 20, 24, 24, 960),
    Task("proenfo_gfc17", "proenfo", 168, 20, 24, 24, 960),
    Task("entsoe_1H", "entsoe", 168, 20, 24, 24, 960),
    *(
        Task(f"epf_{region}", "epf", 24, 20, 24, 24, 960)
        for region in ("be", "de", "fr", "np", "pjm")
    ),
    Task("rohlik_sales_1D", "rohlik", 14, 1, 7, 12, 336, ("sales",), "2023-12-15"),
    Task("rossmann_1D", "rossmann", 48, 10, 7, 12, 392, ("Sales",)),
    Task("hermes", "hermes", 52, 1, 1, 8, 192),
    Task("walmart", "walmart", 39, 1, 1, 4, 96),
    Task("m5_1D", "m5", 28, 1, 7, 28, 840),
    Task("favorita_stores_1D", "favorita", 28, 10, 7, 28, 840, ("sales",)),
    Task("solar_with_weather_1H", "solar_with_weather", 24, 20, 24, 24, 960),
    Task("kdd_cup_2022_30T", "kdd_cup_2022", 96, 10, 48, 24, 960, ("Patv",)),
    Task(
        "ETT_1H",
        "ETT",
        168,
        20,
        24,
        24,
        960,
        ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"),
    ),
    Task("jena_weather_1H", "jena_weather", 24, 20, 24, 24, 960, channels(21)),
    Task("bizitobs_l2c_1H", "bizitobs_l2c", 24, 20, 24, 24, 960, channels(7)),
    Task("boomlet_1855", "boomlet", 24, 20, 24, 24, 960, channels(52)),
    Task(
        "uk_covid_nation_1D/new",
        "uk_covid",
        28,
        20,
        7,
        8,
        162,
        ("new_cases", "new_deaths", "new_admissions"),
    ),
    Task("fred_md_2025/cee", "fred", 12, 20, 1, 12, 480, ("PAYEMS", "CPIAUCSL", "FEDFUNDS")),
    Task("gvar", "gvar", 8, 10, 4, 4, 96, ("y", "Dp", "eq", "ep", "r", "lr")),
)


def _read(t):
    key = t.name.split("/")[0]
    directory = SOURCE / key
    if not directory.is_dir():
        directory = SOURCE.joinpath(*key.rsplit("_", 1))
    data = pq.read_table(directory, columns=["id", "timestamp", *t.labels], use_threads=False)
    assert len(set(data["id"].to_pylist())) == len(data)
    return data


def _cutoffs(times, t):
    # fev.Task uses the horizon as the step size by default. Timestamp
    # cutoffs are inclusive, hence the right insertion position.
    if t.cutoff:
        initial = np.datetime64(t.cutoff, "D")
        cuts = initial + np.arange(t.windows) * np.timedelta64(t.horizon, "D")
        return np.searchsorted(times, cuts, side="right")
    return len(times) - np.arange(t.windows, 0, -1) * t.horizon


def _sample(t, limit):
    assert 18 * t.h + 2 <= t.length <= 2048 and t.h <= t.horizon
    table = _read(t)
    # Assign random priorities before checking eligibility. Take the first
    # complete pairs in that order, independent of forecast performance.
    rng = np.random.default_rng(crc32(t.name.encode()))
    shape = (len(table), len(t.labels), t.windows)
    n = int(np.prod(shape))
    pool = np.unravel_index(rng.permutation(n), shape)
    samples = []
    for row, ch, win in zip(*pool):
        times = table["timestamp"][row].values.to_numpy(zero_copy_only=False)
        i = int(_cutoffs(times, t)[win])
        if i < t.length or i + t.horizon > len(times):
            continue
        data = table[t.labels[ch]][row].values.to_numpy(zero_copy_only=False)
        assert len(data) == len(times)
        ctx = data[i - t.length : i]
        obs = data[i : i + t.h]
        if not (np.isfinite(ctx).all() and np.isfinite(obs).all()):
            continue
        # Check scale before the earliest of 16 historical blocks. Do
        # not test for variation or positivity in the realised outcome.
        if np.ptp(ctx[: -16 * t.h]) == 0:
            continue
        samples.append((row, ch, win, ctx.copy(), obs.copy()))
        if len(samples) == limit:
            break
    if not samples:
        raise ValueError(f"No eligible observations for {t.name}")
    assert len({tuple(s[:3]) for s in samples}) == len(samples)
    past = np.stack([s[3] for s in samples]).astype(np.float64)
    future = np.stack([s[4] for s in samples]).astype(np.float64)
    assert past.shape == (len(samples), t.length) and future.shape == (len(samples), t.h)
    return past, future, samples


def batches(limit=128):
    """Yield task, context [B,L], contiguous outcome [B,H], seasonality, family."""
    for t in TASKS:
        x, y, _ = _sample(t, limit)
        yield t.name, x, y, t.period, t.family


def _verify(t, cfg, x, y, rows):
    """Reconstruct every selected prefix and target from fev.Task cutoffs."""
    import fev

    ref = fev.Task(**cfg)
    labels = (ref.target,) if isinstance(ref.target, str) else tuple(ref.target)
    # fev.Task sorts target names. Each target is scored separately.
    assert sorted(labels) == sorted(t.labels) and t.name.split("/")[0] == ref.dataset_config
    assert (ref.horizon, ref.num_windows, ref.seasonality) == (t.horizon, t.windows, t.period)
    # A single timestamp cutoff requires no frequency or time offset.
    cutoffs = [ref.initial_cutoff] if ref.num_windows == 1 else ref.cutoffs
    data = _read(t)
    for r, (item, channel, window, *_) in enumerate(rows):
        z = data[t.labels[channel]][item].values.to_numpy(zero_copy_only=False)
        dates = data["timestamp"][item].values.to_numpy(zero_copy_only=False)
        cutoff = cutoffs[window]
        if isinstance(cutoff, str):
            idx = np.count_nonzero(dates <= np.datetime64(cutoff))
        else:
            idx = len(z) + cutoff if cutoff < 0 else cutoff
        np.testing.assert_array_equal(x[r], z[idx - t.length : idx])
        np.testing.assert_array_equal(y[r], z[idx : idx + t.h])
        sub = dates[idx - t.length : idx + t.h]
        assert np.all(np.diff(sub) > np.timedelta64(0, "ns"))
        if t.family in ("gvar", "fred"):
            months = np.diff(sub.astype("datetime64[M]")).astype(int)
            assert np.all(months == (3 if t.family == "gvar" else 1))
        else:
            assert len(np.unique(np.diff(sub))) == 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, help="Local fev-bench tasks.yaml")
    args = parser.parse_args()
    if args.verify:
        import yaml

        definitions = yaml.safe_load(args.verify.read_text())["tasks"]
        refs = {c.get("task_name", c["dataset_config"]): c for c in definitions}
    total = 0
    for t in TASKS:
        x, y, rows = _sample(t, 128)
        if args.verify:
            _verify(t, refs[t.name], x, y, rows)
        total += len(y)
        print(
            t.name,
            x.shape,
            y.shape[1],
            "channels",
            len({(r, c) for r, c, *_ in rows}),
            "windows",
            len({w for _, _, w, *_ in rows}),
            flush=True,
        )
    print(len(TASKS), "tasks", len({t.family for t in TASKS}), "families", total, "cases")

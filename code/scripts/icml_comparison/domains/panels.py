"""Construct complete forecast windows with separate earlier and later time periods."""

from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/experiments/icml_comparison/domains"
NOTE = ROOT / "results/papers/icml_forecast_domains"
FEV = (
    Path.home()
    / ".cache/huggingface/hub/datasets--autogluon--fev_datasets/snapshots/d3e7e720f4158eab03ebcb021f1cce779cd92acc"
)
sys.path.insert(0, str(ROOT / "code/scripts/icml_comparison/families"))
import fit

tr = fit.tr
SOURCES = ("noaa", "seattle", "redset", "favorita", "cases", "admissions", "sense", "uci")
DAILY = ("favorita", "cases", "admissions")


def source_data(folder, field, minutes):
    path = next((FEV / folder).glob("*.parquet"))
    t = pq.read_table(path, columns=["id", "timestamp", field], use_threads=False)
    assert len(set(t["id"].to_pylist())) == len(t)
    for i in range(len(t)):
        dates = t["timestamp"][i].values.to_numpy().astype("datetime64[m]")
        y = t[field][i].values.to_numpy(zero_copy_only=False).astype("f")
        assert len(y) == len(dates) and np.all(np.diff(dates) == np.timedelta64(minutes, "m"))
        yield i, dates[0], y


def combine(pairs, later):
    def arrays(data):
        j, dt, x, sc = map(np.asarray, zip(*data, strict=True))
        assert np.isfinite(x).all() and (sc > 0).all()
        return x.astype("f"), sc.astype(float), j, j, dt

    a = arrays(pairs)
    x, s, j, g, d = arrays(later)
    if len(j) % 2:
        x = np.concatenate([x, x[-1:]])
    return a, (x.reshape(-1, 2, x.shape[-1]), j, s, g, d)


def traffic():
    # Weekdays, 04:45 and 06:00 for the same 06:00--10:00 block.
    choice = set(np.random.default_rng(20261221).choice(323, 64, replace=False))
    later = []
    pairs = []
    cut = 273
    for i, start, y in source_data("LOOP_SEATTLE/5T", "target", 5):
        if i not in choice:
            continue
        assert start == np.datetime64("2015-01-01") and len(y) == 365 * 288

        def row(day):
            k = 288 * day + 72
            return y[k - 351 : k + 48]

        # The first Monday of 2015 was January 5.
        for day in range(4 + i % 5, cut - 15, 28):
            dates = np.array([day, day + 14])
            x = np.stack([row(d) for d in dates])
            if np.isfinite(x).all():
                pairs.append((i, dates, x, 100.0))
        for day in range(cut, 365):
            if (day + 3) % 7 < 5 and np.isfinite(row(day)).all():
                later.append((i, day, row(day), 100.0))
    return combine(pairs, later)


def weather():
    sys.path.insert(0, str(ROOT / "code/scripts/icml_2027"))
    sys.path.insert(0, str(ROOT / "results/experiments/icml_comparison/recall/issue_extension"))
    import issue_weather

    return issue_weather.episodes()


@lru_cache(maxsize=10)
def get(src):
    if src == "noaa":
        return weather()
    if src == "seattle":
        return traffic()
    if src in ("sense", "uci"):
        return tr.ft.ordered(src), tr.ft.later(src)
    if src == "redset":
        return cloud()
    if src in DAILY:
        return weekly(src)
    raise ValueError(src)


def prepare(src):
    a, b = get(src)
    x, s, idx, g, d = a
    z, j, sz, gz, dz = b
    h, lag, forecast = (56, 7, 7) if src in DAILY else (336, 15, 48)
    width = h + lag + forecast
    perday = 1 if src in DAILY else 24 if src == "noaa" else 48 if src in ("sense", "uci") else 288
    assert x.shape == (len(idx), 2, width) and z.shape == ((len(j) + 1) // 2, 2, width)
    assert np.isfinite(x).all() and np.isfinite(z).all() and (s > 0).all() and (sz > 0).all()
    assert (dz.min() - d.max()) * perday >= width
    for ds, groups, size in [(d.ravel(), idx.repeat(2), width), (dz, j, forecast)]:
        for i in np.unique(groups):
            assert (np.diff(np.sort(ds[groups == i])) * perday >= size).all()
    print(
        src,
        len(x) * 2,
        len(np.unique(idx)),
        len(np.unique(d)),
        len(j),
        len(np.unique(j)),
        len(np.unique(dz)),
        flush=True,
    )
    return a, b


def on_gpu(src):
    import torch

    (x, sc, *_), (z, j, sz, *_) = prepare(src)
    return (
        torch.as_tensor(x.reshape(-1, x.shape[-1]), device="cuda"),
        sc.repeat(2),
        torch.as_tensor(z.reshape(-1, z.shape[-1])[: len(j)], device="cuda"),
        sz,
    )


def cloud():
    # A four-hour block starting at noon, using release timestamps as given.
    cut = np.datetime64("2024-05-01")
    begin = np.datetime64("2024-03-01")
    pairs = []
    later = []
    for i, start, y in source_data("redset/5T", "target", 5):
        e = int((cut - start) / np.timedelta64(5, "m"))
        if e <= 0:
            continue

        def row(day):
            k = int(
                (begin + np.timedelta64(day, "D") + np.timedelta64(12, "h") - start)
                / np.timedelta64(5, "m")
            )
            if k < 351 or k + 48 > len(y):
                return None
            out = y[k - 351 : k + 48]
            return out if np.isfinite(out).all() else None

        # The scale uses the earlier observations only.
        scale = np.nanmean(np.abs(y[:e]), dtype=float)
        if not np.isfinite(scale) or scale <= 0:
            continue
        pos = []
        for d in range(2 + i % 7, 60 - 7, 14):
            z = [row(d), row(d + 7)]
            if all(a is not None for a in z):
                pos.append((i, [d, d + 7], np.stack(z), scale))
        pairs.extend(pos)
        if pos:
            for d in range(61, 92):
                u = row(d)
                if u is not None:
                    later.append((i, d, u, scale))
    return combine(pairs, later)


def weekly(src):
    # Boundaries are Mondays. Keep the final 26 or 52 full weeks for later evaluation.
    folder, field, cut = {
        "favorita": ("favorita_transactions/1D", "transactions", "2016-08-15"),
        "cases": ("uk_covid_utla/1D", "new_cases", "2021-08-23"),
        "admissions": ("hospital_admissions/1D", "target", "2023-09-25"),
    }[src]
    cut = np.datetime64(cut, "D")
    assert (cut.astype(int) + 3) % 7 == 0
    pairs = []
    later = []
    for i, start, y in source_data(folder, field, 1440):
        off = int((cut - start.astype("datetime64[D]")).astype(int))
        scale = np.nanmean(abs(y[:off]), dtype=float)
        if not np.isfinite(scale) or scale <= 0:
            continue

        def row(d):
            assert d % 7 == 0 and 63 <= off + d <= len(y) - 7
            z = y[off + d - 63 : off + d + 7]
            return z if np.isfinite(z).all() else None

        # Stagger across series. Adjacent periods do not share even an input.
        take = []
        for d in range(-70 - 7 * (i % 10), -off + 62, -70):
            z = row(d)
            if z is not None:
                take.append((d, z))
        for k in range(0, len(take) - 1, 2):
            pair = take[k : k + 2][::-1]
            pairs.append((i, [p[0] for p in pair], np.stack([p[1] for p in pair]), scale))
        if len(take) >= 2:
            for d in range(0, len(y) - off - 6, 7):
                z = row(d)
                if z is not None:
                    later.append((i, d, z, scale))
    return combine(pairs, later)

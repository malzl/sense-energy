"""Intraday forecasts for remaining readings. No individual forecasts written."""

import numpy as np
from pathlib import Path
import pandas as pd
import sys

ROOT = Path(__file__).parent.resolve()
S = ROOT.parents[1] / "icml_spans"
sys.path.insert(0, str(S))
from temporal_selection import split, fit_indices, load, TASKS
from temporal_test import comparisons

ORIGINS = (4, 8, 12, 16, 20)
LEADS = (1, 2, 4)
NT = len(ORIGINS) * len(LEADS)
TAU = (np.arange(25) + 0.5) / 25


def trainidx(task):
    meta, tr, va = split(task)
    elig = fit_indices(task, meta)
    assert meta.day.values[tr].max() < meta.day.values[va].min() - 1
    assert np.isin(tr, elig).all() and np.isin(va, elig).all()
    return meta, tr, va, elig


def weights(meta):
    return (len(meta) / meta.j.nunique() / meta.groupby("j").j.transform("count")).to_numpy()


def profiles(task, part):
    meta = pd.read_csv(S / "local" / task / part / "index.csv")
    y = load(task, part, "y")
    p = load(task, part, "daily")
    assert len(y) == len(meta) and p.shape == (len(y), 28, y.shape[1])
    return meta, y, p


def get_features(meta, y, p):
    # This function never reads y on or beyond the update time for each row.
    t = y.shape[-1]
    n = len(y)
    assert t % 24 == 0
    freq = t // 24
    q = np.quantile(p, [0.1, 0.25, 0.5, 0.75, 0.9], axis=1).transpose(1, 2, 0)
    med = q[:, :, 2]
    band = (q[:, :, 4] - q[:, :, 0]) / 2.563
    out = []
    for o in ORIGINS:
        end = o * freq
        # The input observations cover four hours only, including the last completed interval.
        yy = y[:, end - 4 * freq : end]
        mm = med[:, end - 4 * freq : end]
        b = band[:, end - 4 * freq : end]
        err = yy - mm
        last = yy[:, -1]
        e = err[:, -1]
        for lead in LEADS:
            pos = end + lead * freq - 1
            qq = q[:, pos]
            m = med[:, pos]
            s = band[:, pos]
            base = np.stack([m, last, m + e], 1)
            # Scale from observable uncertainty and local variation. Positive floor relative to past mean.
            amp = np.maximum.reduce([abs(m), abs(mm[:, -1]), abs(last), np.ones(n) * 1.0e-6])
            scale = np.sqrt(
                (s**2 + b[:, -1] ** 2) / 2
                + (0.08 * e) ** 2
                + (0.04 * amp) ** 2
                + (0.35 * np.mean(np.abs(np.diff(yy, axis=1)), axis=1)) ** 2
                + 1e-10
            )
            tr = lambda a: (a - m) / scale
            week = meta.week.to_numpy()
            common = [
                np.full(n, lead / 4),
                np.full(n, np.log(freq + 1)),
                np.sin(2 * np.pi * week / 7),
                np.cos(2 * np.pi * week / 7),
                week >= 5,
            ]
            for k in (1, 2):
                common.extend(
                    [
                        np.full(n, np.sin(2 * np.pi * k * o / 24)),
                        np.full(n, np.cos(2 * np.pi * k * o / 24)),
                    ]
                )
            x = common + [
                m / scale,
                e / scale,
                tr(last),
                tr(mm[:, -1]),
                s / scale,
                b[:, -1] / scale,
                (s - b[:, -1]) / scale,
                np.mean(yy <= 0, 1),
                np.mean(yy > mm, 1),
            ]
            for f in [0, 1, 3, 4]:
                x.extend([tr(qq[:, f]), (q[:, end - 1, f] - mm[:, -1]) / scale])
            for z in [1, 2, 3, 4]:
                j = -z * freq
                x.extend(
                    [
                        tr(yy[:, j]),
                        err[:, j] / scale,
                        (err[:, j] - e) / scale,
                        err[:, j:].mean(1) / scale,
                        err[:, j:].std(1) / scale,
                        b[:, j:].mean(1) / scale,
                        (yy[:, j:].mean(1) - last) / scale,
                    ]
                )
            x.extend(
                [
                    (last - yy[:, -2]) / scale,
                    (e - err[:, -2]) / scale,
                    (last - yy.max(1)) / scale,
                    (last - yy.min(1)) / scale,
                    (m - med[:, pos - freq]) / scale,
                    (m - med[:, pos - freq + 1]) / scale,
                    (last - yy.mean(1)) / scale,
                    np.mean(abs(np.diff(yy)), 1) / scale,
                ]
            )
            a = p[:, :, end - 1]
            d = p[:, :, pos] - a
            x.extend(
                [
                    d.std(1) / scale,
                    np.mean(a <= last[:, None], 1),
                    (
                        (a - a.mean(1, keepdims=True))
                        * (p[:, :, pos] - p[:, :, pos].mean(1, keepdims=True))
                    ).mean(1)
                    / scale**2,
                ]
            )
            # Same time features, raw readings and summaries for direct reforecast.
            raw = common + [
                m,
                last,
                mm[:, -1],
                e,
                s,
                b[:, -1],
                scale,
                qq[:, 0],
                qq[:, 1],
                qq[:, 3],
                qq[:, 4],
            ]
            for z in (1, 2, 3, 4):
                j = -z * freq
                raw += [
                    yy[:, j],
                    mm[:, j],
                    err[:, j],
                    yy[:, j:].mean(1),
                    err[:, j:].mean(1),
                    err[:, j:].std(1),
                    yy[:, j:].std(1),
                ]
            raw += [
                yy[:, -2],
                mm[:, -2],
                yy.max(1),
                yy.min(1),
                yy.mean(1),
                d.std(1),
                np.mean(a <= last[:, None], 1),
            ]
            out.append(
                (
                    np.stack(x, 1),
                    np.stack(raw, 1),
                    base,
                    scale[:, None],
                    np.sort(p[:, :, pos], 1),
                    yy[:, -1, None],
                    e[:, None],
                    s[:, None],
                    b[:, -1, None],
                )
            )
    vals = [np.stack(z, 1) for z in zip(*out)]
    assert all(np.isfinite(v).all() for v in vals)
    return dict(zip(["x", "raw", "anchor", "scale", "prior", "last", "err", "sf", "sp"], vals))


def dataset(task, part):
    meta, y, p = profiles(task, part)
    f = get_features(meta, y, p)
    f["target"] = np.stack(
        [y[:, (o + h) * y.shape[-1] // 24 - 1] for o in ORIGINS for h in LEADS], 1
    )
    return meta, f


def crps(q, y):
    # Empirical CRPS of equal-weight atoms. Sorted forecasts.
    k = q.shape[-1]
    return np.mean(np.abs(q - y[..., None]), axis=-1) - np.sum(
        q * ((np.arange(k) * 2 + 1 - k) / (k * k)), axis=-1
    )


def score(q, target):
    q = np.maximum(np.sort(q, axis=-1), 0)
    assert np.isfinite(q).all() and q.shape[:-1] == target.shape
    c = crps(q, target) * 100
    n = q.shape[-1]
    cov = (target >= q[..., round(0.1 * n - 0.5)]) & (target <= q[..., round(0.9 * n - 0.5)])
    res = {
        "crps": c.mean(1),
        "coverage": 100 * cov.mean(1),
        "mae": 100 * np.mean(np.abs(np.median(q, axis=-1) - target), axis=1),
    }
    for k, h in enumerate(LEADS):
        res["crps_" + str(h)] = c[:, k :: len(LEADS)].mean(1)
    return res


def summarize(task, meta, results, out, refs):
    names = [
        "history",
        "nested",
        "direct",
        "separate",
        "fixed",
        "alternative",
        "rank_choice",
        "hindsight",
    ]
    repl = dict(zip(refs, names))
    assert not (set(results) & set(names))
    d = comparisons(task, meta, {repl.get(k, k): v for k, v in results.items()}, 14)
    d[["method", "ref"]] = d[["method", "ref"]].replace({v: k for k, v in repl.items()})
    d.to_csv(ROOT / out, index=False)
    return d


def index(rows):
    return (rows[:, None] * NT + np.arange(NT)).reshape(-1)

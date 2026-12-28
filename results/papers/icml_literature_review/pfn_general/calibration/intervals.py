"""Explore one forecast value per equiprobable interval instead of a fixed midpoint."""

from concurrent.futures import ThreadPoolExecutor
from zlib import crc32

import numpy as np
from benchmark import inputs
from combine_paths import assign, exact
from evaluate import diagnostic, report, summary
from optimality.certificate import objective, pairwise
from public_inputs import tasks
from streams import LEVELS, Q13, hospital, quantiles


def limits(q, lv, n):
    p = np.arange(n + 1) / n
    k = (np.searchsorted(lv, p) - 1).clip(0, len(lv) - 2)
    a = ((p - lv[k]) / (lv[k + 1] - lv[k])).clip(0, 1)
    z = (q[..., k] + (q[..., k + 1] - q[..., k]) * a).swapaxes(1, 2)
    return z[:, :-1], z[:, 1:]


def project(z, lo, hi):
    ranks = z.argsort(axis=1, kind="stable").argsort(axis=1)
    return z.clip(np.take_along_axis(lo, ranks, axis=1), np.take_along_axis(hi, ranks, axis=1))


def relax(x, start, lo, hi, lam=4.0, sweeps=6):
    n = x.shape[2]
    count = np.r_[1, np.full(n - 2, 2), 1]
    y = start.copy()
    for _ in range(sweeps):
        for j in (0, 1):
            delta = np.pad(y - x, ((0, 0), (0, 0), (1, 1)))
            centre = x + lam * (delta[:, :, 2:] + delta[:, :, :-2]) / (1 + lam * count)
            y[:, :, j::2] = project(centre[:, :, j::2], lo[:, :, j::2], hi[:, :, j::2])
    np.testing.assert_array_equal(np.sort(y, axis=1), np.sort(y, axis=1).clip(lo, hi))
    assert np.all(objective(x, y, lam) <= objective(x, start, lam) * (1 + 1e-8) + 1e-9)
    return y


def one(x, raw, lv, y, fam, name="", dates=None):
    n = x.shape[1]
    m = quantiles(raw, n, lv)
    lo, hi = limits(raw, lv, n)
    np.testing.assert_array_equal(m, m.clip(lo, hi))
    paths = {"native": x, "rank": assign(x, m), "pairs": pairwise(x, exact(x, m), lam=4, sweeps=2)}
    paths["project"] = project(x, lo, hi)
    paths["relax"] = relax(x, paths["pairs"], lo, hi)
    paths["relax_rank"] = relax(x, paths["rank"], lo, hi)
    paths["midpoints_again"] = assign(paths["relax"], m)
    # Smoothing control without interval constraints, with endpoints reflected.
    from scipy.ndimage import gaussian_filter1d

    paths["filter"] = x + gaussian_filter1d(paths["rank"] - x, 1.5, axis=-1)
    if dates is not None:
        paths = {k: p.clip(min=0) for k, p in paths.items()}
    row = dict(
        n=len(y),
        name=name,
        family=fam,
        metrics={k: summary(v, y, more=True) for k, v in paths.items()},
        diag={k: diagnostic(v, y) for k, v in paths.items()},
    )
    if dates is not None:
        row["dates"] = dates
    return row


def public(task):
    name, fam, x, q, _, y = inputs(task)
    v = x[:, np.random.default_rng(crc32(name.encode()) + 741).permutation(64)[:32]]
    return one(v, q[:, 0], LEVELS, y, fam, name)


if __name__ == "__main__":
    refs = ["native", "rank", "pairs", "project", "filter"]
    with ThreadPoolExecutor(max_workers=4) as executor:
        report(list(executor.map(public, tasks())), refs, "public_intervals")
    a = []
    b = []
    for g in hospital():
        i = g["subset"]
        extra = dict(y=g["y"][i], fam=g["group"], dates=g["dates"][i])
        a.append(one(g["path"], g["q"][i, :48], LEVELS, **extra))
        b.append(one(g["path"], g["mixed"][i], Q13, **extra))
    report(a, refs, "nhs_intervals")
    report(b, refs, "nhs_weather_intervals")

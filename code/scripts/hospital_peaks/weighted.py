"""Quantile-weighted CRPS of the seven-day benchmark by site and half-hour of lead.

    python weighted.py large base c2 cpu_uni ...     one file per method in private/
    python weighted.py --levels large cpu_uni        loss at each quantile level by day
    python weighted.py --peak large base             direct forecasts of the daily maximum

Gneiting and Ranjan (2011): the quantile loss at each probability a, times a
weight v(a), integrated over a. v = 1 gives the CRPS, v = a**2 stresses the upper
quantiles, v = (1 - a)**2 the lower ones. All are proper scores. Same forecasts,
cases and scaling as Table 1. The unweighted score must equal the stored one.
Reads existing forecasts only. Site-level results stay in private/.
"""

import os
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))

from cadence_scores import path_for, schema  # noqa: E402
from cpu_residuals import Replay  # noqa: E402
from dispatch import SPECS  # noqa: E402
from grid import P, load  # noqa: E402
from numba import njit  # noqa: E402
from stream import RAM  # noqa: E402

HOME = ROOT / "results/experiments/clinical_review/profiles/figure_agent/current/fig4_peaks"
PRIVATE = HOME / "private"
NAMES = ["n", "crps", "upper", "lower", "loss90", "loss95", "loss99", "cover90"]
NODE = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
MASS = np.array([5.0, 8.0, 5.0]) / 18


@njit(cache=True)
def weighted(q, p, y):
    """Exact integrals for quantiles joined by straight lines, flat beyond the ends."""
    out = np.zeros(3)
    m = len(p)
    for i in range(m + 1):
        lo, a = (0.0, q[0]) if i == 0 else (p[i - 1], q[i - 1])
        hi, b = (1.0, q[m - 1]) if i == m else (p[i], q[i])
        cut = lo + (hi - lo) * (y - a) / (b - a) if a < y < b else hi
        for left, right in ((lo, cut), (cut, hi)):
            if right <= left:
                continue
            for k in range(3):  # three Gauss points are exact for this polynomial
                t = 0.5 * (left + right) + 0.5 * (right - left) * NODE[k]
                x = a + (b - a) * (t - lo) / (hi - lo)
                v = 2 * ((y <= x) - t) * (x - y) * MASS[k] * (right - left)
                out[0] += v
                out[1] += v * t * t
                out[2] += v * (1 - t) * (1 - t)
    return out


@njit(cache=True)
def score(y, q, p, at, total):
    for j in range(y.shape[0]):
        for h in range(y.shape[1]):
            v = y[j, h]
            if not np.isfinite(v):
                continue
            r = total[j, h]
            r[0] += 1
            r[1:4] += weighted(q[j, h], p, v)
            for k in range(3):
                x = q[j, h, at[k]]
                r[4 + k] += 2 * ((v <= x) - p[at[k]]) * (x - v)
            r[7] += v <= q[j, h, at[0]]


@njit(cache=True)
def by_level(y, q, p, total):
    """Loss at every level, its part from readings above the quantile and their count."""
    for j in range(y.shape[0]):
        for h in range(y.shape[1]):
            v = y[j, h]
            if not np.isfinite(v):
                continue
            r = total[j, h // 48]
            for k in range(len(p)):
                x = q[j, h, k]
                r[k, 0] += 1
                r[k, 1] += 2 * ((v <= x) - p[k]) * (x - v)
                if v > x:
                    r[k, 2] += 2 * p[k] * (v - x)
                    r[k, 3] += 1


def levels(key):
    a = load("main")
    p, read = forecasts(key, a)
    anchors, stop = a["anchors"], a["split"][-1]
    total = np.zeros((29, 77, 7, len(p), 4))
    for g, b in zip((anchors - anchors[0]) // (48 * 14), anchors, strict=True):
        with np.load(path_for(key, b, 0)) as f:
            ok = np.isfinite(f["crps"])
        t = np.arange(b, b + 336).clip(max=stop - 1)
        obs = (np.where(ok, a["y"][t].T, np.nan) / a["scale"][:, None]).astype("f")
        by_level(obs, read(int(b)), p, total[g])
    tmp = PRIVATE / f"levels_{key}.{os.getpid()}.part.npz"
    np.savez_compressed(tmp, total=total, p=p)
    tmp.replace(PRIVATE / f"levels_{key}.npz")
    print("levels", key, int(total[..., 0, 0].sum()), flush=True)


def forecasts(key, a):
    if key.startswith("cpu_"):
        replay = Replay(key[4:])
        return P, lambda b: replay.forecast(b, [0])[0, :, :336]
    revision, p = schema(SPECS[key][0])

    def read(b):
        with np.load(RAM / "native" / key / str(b) / "00.npz") as f:
            assert f["origin"].item() == b and f["revision"].item() == revision
            return (f["q"][:, :336] / a["scale"][:, None, None]).astype("f")

    return p, read


def half_hours(key):
    a = load("main")
    p, read = forecasts(key, a)
    at = np.array([np.argmin(abs(p - v)) for v in (0.9, 0.95, 0.99)])
    np.testing.assert_allclose(p[at], [0.9, 0.95, 0.99])
    start, stop = a["split"][-2:]
    anchors = a["anchors"]
    block = (anchors - anchors[0]) // (48 * 14)
    total = np.zeros((29, 77, 336, len(NAMES)))
    for g, b in zip(block, anchors, strict=True):
        with np.load(path_for(key, b, 0)) as f:
            stored = f["crps"]
        t = np.arange(b, b + 336).clip(max=stop - 1)
        obs = np.where(np.isfinite(stored), a["y"][t].T, np.nan)
        obs = (obs / a["scale"][:, None]).astype("f")
        before = total[g, ..., 1].sum()
        score(obs, read(int(b)), p, at, total[g])
        np.testing.assert_allclose(total[g, ..., 1].sum() - before, np.nansum(stored), rtol=2e-5)
    assert total[..., 0].sum() == 9_584_082 and start < stop
    save(key, total)


def daily_peak(key):
    """Chronos-3 forecasts of the maximum of each of the next seven complete dates."""
    a = load("main")
    _, p = schema(SPECS[key][0])
    at = np.array([np.argmin(abs(p - v)) for v in (0.9, 0.95, 0.99)])
    days = a["y"].reshape(-1, 48, 77) / a["scale"]
    peak = np.where(a["clock_change"][::48, None], np.nan, days.max(1))  # NaN if incomplete
    anchors = a["anchors"]
    block = (anchors - anchors[0]) // (48 * 14)
    total = np.zeros((29, 77, 7, len(NAMES)))
    last = a["split"][-1] // 48
    for g, b in zip(block, anchors, strict=True):
        with np.load(RAM / "native" / key / str(b) / "00.npz") as f:
            q = (f["daily"][:, :, 1] / a["scale"][:, None, None]).astype("f")
        first = (b + 47) // 48
        obs = np.full((77, 7), np.nan)
        for k in range(7):
            d = first + k
            if d < last and a["clock"][48 * d + 47] == a["clock"][b - 1]:
                obs[:, k] = np.where(a["ok"][b], peak[d], np.nan)
        score(obs, q, p, at, total[g])
    save("peak_" + key, total)


def save(name, total):
    tmp = PRIVATE / f"{name}.{os.getpid()}.part.npz"
    np.savez_compressed(tmp, total=total, names=np.array(NAMES))
    tmp.replace(PRIVATE / f"{name}.npz")
    x = total.sum((0, 2))
    print(name, int(x[:, 0].sum()), dict(zip(NAMES[1:], (100 * (x[:, 1:] / x[:, :1]).mean(0)).round(3), strict=True)), flush=True)  # fmt: skip


if __name__ == "__main__":
    os.umask(0o077)
    run = daily_peak if "--peak" in sys.argv else levels if "--levels" in sys.argv else half_hours
    for name in [v for v in sys.argv[1:] if not v.startswith("--")]:
        run(name)

"""Rolling recalibration of complete marginal quantile forecasts.

Use the local issue cache on the scoring host. No upload or model training.
Each forecast day enters the rolling fit only after its last half-hour ends.
"""

import argparse
import os
import shutil
import time
from collections import deque
from functools import lru_cache

import numpy as np
from cadence_scores import SITE, path_for
from cpu_residuals import Replay
from grid import HALF, PRIV, P, load
from numba import njit
from site_forecasts import expected_counts, read_method
from stream import RAM
from verify import exact

ROOT = PRIV / "recalibration"
PUBLIC = PRIV.parent / "recalibration"
TYPES = ("original", "pooled", "site", "clock", "affine")
WINDOW = 56
PRIOR = 14
OFFSETS = np.arange(-2, 3) / 20
SCALES = np.arange(7, 14) / 10
FIELDS = (
    "crps",
    "mae",
    "bias",
    "coverage50",
    "coverage80",
    "coverage90",
    "width80",
    "twcrps95",
    "brier95",
    "event95",
    "prob95",
    "above90",
    "below10",
)
VISITS = ("cpu_visit", "cpu_visits", "cpu_stale", "visit", "visits", "stale")


@njit(cache=True)
def pit_bin(q, p, y, u):
    """Randomised PIT at point masses. Store only its bin on the native probability grid."""
    j = np.searchsorted(q, y)
    if j < len(p) and q[j] == y:
        k = np.searchsorted(q, y, side="right")
        lo = 0.0 if j == 0 else p[j]
        hi = 1.0 if k == len(p) else p[k - 1]
        return np.searchsorted(p, lo + u * (hi - lo))
    return j


@njit(cache=True)
def inverse_indices(hist, p, prior):
    """Inverse of linearly interpolated empirical PIT CDF shrunk to uniform.
    Return fractional indices into Q, with constant outer tails.
    """
    n = hist.sum()
    out = np.empty(len(p))
    if n == 0:
        for i in range(len(p)):
            out[i] = i
        return out
    k = 0
    count = hist[0]
    prev = 0.0
    edge = (count + prior * p[0]) / (n + prior)
    for i in range(len(p)):
        while k < len(p) - 1 and edge < p[i]:
            k += 1
            prev = edge
            count += hist[k]
            edge = (count + prior * p[k]) / (n + prior)
        if k == 0:
            out[i] = 0.0
        elif edge < p[i]:
            out[i] = len(p) - 1.0
        else:
            out[i] = k - 1 + (p[i] - prev) / (edge - prev)
    return out


@njit(cache=True)
def affine_add(cost, q, p, y, base, med, width, sums):
    """Score the entire shift/scale grid via the integrated piecewise-linear quantile.

    For a positive scale s, CRPS(c+sX,y) = s CRPS(X,(y-c)/s).
    Fit without a floor. Apply the physical zero floor to the issued quantiles.
    """
    sums[0] = p[0] * q[0]
    for k in range(1, len(q)):
        sums[k] = sums[k - 1] + (p[k] - p[k - 1]) * (q[k] + q[k - 1]) * 0.5
    mean = sums[-1] + (1 - p[-1]) * q[-1]
    by_y = stop_loss(q, p, sums, mean, y)
    for i, shift in enumerate(OFFSETS):
        for j, s in enumerate(SCALES):
            z = med + (y - med - width * shift) / s
            cost[i, j] += s * (base + 2 * (stop_loss(q, p, sums, mean, z) - by_y) - (z - y))


@njit(cache=True)
def stop_loss(q, p, sums, mean, z):
    # Integral of the CDF through z = E[(z-X)+].
    if z <= q[0]:
        return 0.0
    if z >= q[-1]:
        return z - mean
    i = np.searchsorted(q, z)
    dif = z - q[i - 1]
    return z * p[i - 1] - sums[i - 1] + 0.5 * dif * dif * (p[i] - p[i - 1]) / (q[i] - q[i - 1])


@njit(cache=True)
def fit(hist, loss, widths, p):
    sites = len(hist)
    maps = np.empty((sites, 7, 6, len(p)))
    coef = np.zeros((sites, 7, 2), np.int8)
    for d in range(7):
        total = hist[:, d].sum(axis=0).sum(axis=0)
        pool = inverse_indices(total, p, PRIOR * 48 * sites)
        for i in range(sites):
            local = hist[i, d].sum(axis=0)
            maps[i, d, 0] = pool
            maps[i, d, 1] = inverse_indices(local, p, PRIOR * 48)
            for c in range(4):
                maps[i, d, c + 2] = inverse_indices(hist[i, d, c], p, PRIOR * 12)
            n = local.sum()
            a, b = 2, 3
            if n > 0:
                penalty = PRIOR * 48 * widths[i, d] / n
                best = loss[i, d, a, b]
                for ia, v in enumerate(OFFSETS):
                    for ib, s in enumerate(SCALES):
                        val = loss[i, d, ia, ib] + penalty * (v * v + 0.1 * (s - 1) ** 2)
                        if val < best:
                            a, b, best = ia, ib, val
            coef[i, d, 0] = a
            coef[i, d, 1] = b
    return maps, coef


@njit(cache=True)
def transform(q, z, method, maps, coef, c, med, width):
    if method == 4:
        shift = OFFSETS[coef[0]] * width
        s = SCALES[coef[1]]
        for k in range(len(q)):
            z[k] = max(0.0, med + shift + s * (q[k] - med))
    elif method == 0:
        z[:] = q
    else:
        ix = maps[method - 1 if method < 3 else c + 2]
        for k in range(len(q)):
            a = int(ix[k])
            z[k] = q[a] + (ix[k] - a) * (q[min(a + 1, len(q) - 1)] - q[a])


@njit(cache=True)
def score_issue(q, p, obs, old, thr, slot, rand, maps, coef, ranks):
    """Fit parameters were fixed before this issue's outcomes entered this routine."""
    sites = q.shape[0]
    output = np.zeros((5, sites, 7, 1 + len(FIELDS)))
    residual = np.full((4, sites, 336), np.nan, np.float32)
    bins = np.zeros((sites, 7, 4, len(p) + 1), np.uint8)
    loss = np.zeros((sites, 7, len(OFFSETS), len(SCALES)))
    widths = np.zeros((sites, 7))
    z = np.empty(len(p))
    sums = np.empty(len(p))
    q05, q10, q25, q50, q75, q90, q95 = [
        np.searchsorted(p, u) for u in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
    ]
    for i in range(sites):
        for h in range(336):
            y = obs[i, h]
            if not np.isfinite(y):
                continue
            d = h // 48
            c = (slot + h) % 48 // 12
            x = q[i, h]
            med = x[q50]
            width = max(x[q90] - x[q10], 0.01)
            event = int(y > thr[i])
            for j in range(5):
                transform(x, z, j, maps[i, d], coef[i, d], c, med, width)
                value, tail, prob = exact(z, p, y, thr[i])
                if j == 0:
                    assert abs(value - old[i, h]) < 2e-6 * (1 + value)
                    affine_add(loss[i, d], z, p, y, value, med, width, sums)
                else:
                    residual[j - 1, i, h] = z[q50] - y
                row = output[j, i, d]
                row[0] += 1
                row[1] += value
                row[2] += abs(z[q50] - y)
                row[3] += z[q50] - y
                row[4] += int(z[q25] <= y <= z[q75])
                row[5] += int(z[q10] <= y <= z[q90])
                row[6] += int(z[q05] <= y <= z[q95])
                row[7] += z[q90] - z[q10]
                row[8] += tail
                row[9] += (prob - event) ** 2
                row[10] += event
                row[11] += prob
                row[12] += int(y > z[q90])
                row[13] += int(y < z[q10])
                ranks[j, d, np.searchsorted(z, y)] += 1
            bins[i, d, c, pit_bin(x, p, y, rand[i, h])] += 1
            widths[i, d] += width
    return output, residual, bins, loss, widths


class History:
    """Queue each lead day separately. At issue b use only blocks ending by b."""

    def __init__(self, n, levels):
        self.queue = deque()
        self.hist = np.zeros((n, 7, 4, levels + 1), np.int32)
        self.loss = np.zeros((n, 7, len(OFFSETS), len(SCALES)))
        self.widths = np.zeros((n, 7))
        self.current = -1

    def add(self, b, bins, loss, widths):
        assert b == self.current
        self.queue.append([b, 0, bins, loss, widths])

    def adjust(self, item, d, sign):
        for arr, x in zip((self.hist, self.loss, self.widths), item[2:], strict=True):
            if sign == 1:
                arr[:, d] += x[:, d]
            else:
                arr[:, d] -= x[:, d]

    def before(self, b):
        assert b > self.current
        self.current = b
        for item in reversed(self.queue):
            if item[1] == 7:
                break
            while item[1] < 7 and item[0] + 48 * (item[1] + 1) <= b:
                self.adjust(item, item[1], 1)
                item[1] += 1
        # The 56-day window is defined on the end of each forecast day.
        cut = b - WINDOW * 48
        for item in self.queue:
            if item[0] + 48 > cut:
                break
            for d in range(7):
                end = item[0] + 48 * (d + 1)
                if self.last_cut < end <= cut:
                    self.adjust(item, d, -1)
        while self.queue and self.queue[0][0] + 336 <= cut:
            self.queue.popleft()
        self.last_cut = cut
        assert self.hist.min() >= 0 and self.hist.sum(-1).max() <= 12 * WINDOW


@lru_cache(maxsize=1)
def archive_connection():
    from forecast_store import connect

    return connect()


def forecast(a, key, b, replay, offset=0):
    if replay is not None:
        return replay.forecast(b, [offset])[0, :, :336], P
    path = RAM / "native" / key / str(b) / f"{offset:02d}.npz"
    try:
        with np.load(path) as f:
            assert int(f["origin"]) == b + offset
            p, raw = f["p"], f["q"]
    except FileNotFoundError:
        # The archive worker evicts verified working copies under memory pressure.
        # Read back only an existing forecast, verified with its private receipt.
        from forecast_store import STATE, restore

        if not (STATE / key / str(b) / path.name).is_file():
            raise
        f = restore(*archive_connection(), key, b, offset)
        assert int(f["origin"]) == b + offset
        p, raw = f["p"], f["q"]
    q = (raw[:, :336] / a["scale"][:, None, None]).astype("f")
    return q, p


def evaluate(key, smoke=False, offset=0, issued=None):
    started = time.monotonic()
    label = key if issued is None else "emos_" + key
    path = ROOT / f"{label}_{offset:02d}.npz"
    if not smoke and path.is_file():
        print(key, "cached", flush=True)
        return
    a = load("visit" if key in VISITS else "main")
    anchors = a["anchors"]
    tr, te, _, _, start, end = a["split"]
    scale = a["scale"]
    n = len(scale)
    assert offset in (0, 12, 24, 36)
    assert len(anchors) == (61 if key in VISITS else 399)
    counts = next(expected_counts(a, [offset]))
    if offset == 0:
        read_method(SITE / f"{key}_1440.npz", key, a, counts, 1440)
    thr = np.nanquantile(a["y"][tr:te], 0.95, axis=0) / scale
    replay = Replay(key[4:]) if key.startswith("cpu_") and issued is None else None
    ids = (anchors - anchors[0]) // (14 * 48)
    if smoke:
        jump = np.flatnonzero(np.diff(anchors) != 48)
        ix = np.unique(np.r_[0:10, jump, jump + 1, len(anchors) - 1])
    else:
        ix = np.arange(len(anchors))
    hist = None
    rng = np.random.default_rng(20261222)
    valid_counts = np.zeros((n, 336), np.int64)
    for j, k in enumerate(ix):
        b = anchors[k]
        origin = b + offset
        q, p = forecast(a, key, b, replay, offset) if issued is None else issued(k)
        if j == 0:
            levels = p.copy()
            hist = History(n, len(p))
            ranks = np.zeros((5, 7, len(p) + 1), np.int64)
            blocks = np.zeros((len(TYPES), ids.max() + 1, n, 7, len(FIELDS) + 1))
            fits = np.zeros((len(ix), n, 7, 2), np.int8)
            updates = np.zeros((len(ix), n, 7, 4, len(p) + 1), np.uint8)
            errors = np.empty((len(ix), 4, n, 336), np.float32)
            support = np.zeros((len(ix), 7), np.int32)
            with np.load(SITE / f"{key}_1440.npz") as reference:
                np.testing.assert_array_equal(p, reference["p"])
        np.testing.assert_array_equal(levels, p)
        assert q.shape == (n, 336, len(p))
        ok = a["ok"][origin]
        if not (
            np.isfinite(q[ok]).all()
            and (q[ok, :, 1:] >= q[ok, :, :-1]).all()
            and (q[ok] >= 0).all()
        ):
            raise ValueError(f"{key} invalid quantiles")
        hist.before(origin)
        support[j] = hist.hist.sum((0, 2, 3))
        maps, coef = fit(hist.hist, hist.loss, hist.widths, p)
        assert np.all(np.diff(maps, axis=-1) >= -1e-10)
        fits[j] = coef
        idx = origin + np.arange(336)
        t = idx.clip(max=end - 1)
        valid = (idx >= start) & (idx < end) & (a["clock"][t] == a["clock"][origin - 1])
        assert (a["utc"][t[valid]] == a["utc"][origin] + (idx[valid] - origin) * HALF).all()
        obs = np.where(valid[:, None] & ok, a["y"][t], np.nan) / scale
        if issued is None:
            with np.load(path_for(key, b, offset)) as f:
                assert f["origin"].item() == origin
                np.testing.assert_array_equal(f["split"], a["split"])
                old = f["crps"]
        else:
            from cadence_scores import _values

            old = _values(obs.T, q, p)[0]
        np.testing.assert_array_equal(np.isfinite(old), np.isfinite(obs.T))
        valid_counts += np.isfinite(old)
        result, residual, bins, loss, widths = score_issue(
            q, p, obs.T, old, thr, origin % 48, rng.random((n, 336)), maps, coef, ranks
        )
        assert np.isfinite(result).all()
        if j == 0:
            np.testing.assert_allclose(
                result[1:], np.broadcast_to(result[0], result[1:].shape), rtol=1e-6, atol=1e-6
            )
        np.testing.assert_array_equal(bins.sum((2, 3)), result[0, :, :, 0])
        blocks[:, ids[k]] += result
        errors[j] = residual
        updates[j] = bins
        hist.add(origin, bins, loss, widths)
        if (j + 1) % 100 == 0:
            print(key, j + 1, "issues", round(time.monotonic() - started, 1), "s", flush=True)
    if not smoke:
        np.testing.assert_array_equal(valid_counts, counts)
        assert np.all(blocks[..., 0].sum((1, 2, 3)) == counts.sum())
        assert np.all(ranks.sum((1, 2)) == counts.sum())
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if shutil.disk_usage(path.parent).free < 15 * 2**30:
            raise OSError("Private calibration archive would breach the disk reserve")
        tmp = path.with_suffix(".part.npz")
        # Keep the additional dense residuals in bounded local scratch. Histograms
        # and fit parameters remain durable, so these can be regenerated exactly.
        extra = {"residual": errors}
        if issued is not None or offset:
            if shutil.disk_usage(RAM).free < 36 * 2**30:
                raise OSError("Working memory reserve")
            scratch = RAM / "recalibration_errors" / path.name
            scratch.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            np.savez_compressed(scratch.with_suffix(".part.npz"), residual=errors)
            scratch.with_suffix(".part.npz").replace(scratch)
            extra = {"residual_scratch": np.array(scratch.name)}
        np.savez_compressed(
            tmp,
            levels=levels,
            anchors=anchors,
            offset=offset,
            split=a["split"],
            scale=scale,
            fields=FIELDS,
            methods=TYPES,
            support=support,
            blocks=blocks,
            ranks=ranks,
            window=WINDOW,
            prior=PRIOR,
            updates=updates,
            fits=fits,
            **extra,
        )
        tmp.replace(path)
    print(
        key,
        "smoke" if smoke else "complete",
        len(ix),
        int(valid_counts.sum()),
        round(time.monotonic() - started, 1),
        "s",
        flush=True,
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--offset", type=int, default=0, choices=[0, 12, 24, 36])
    args = parser.parse_args()
    for key in args.keys:
        evaluate(key, args.smoke, args.offset)

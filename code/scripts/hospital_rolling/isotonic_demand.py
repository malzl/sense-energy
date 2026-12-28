"""Recalibrate electricity CDFs by weighted isotonic regression, preserving every native level."""

import argparse
import os
import time

import numpy as np
from conditional_calibration import score_conditional
from grid import HALF, save
from isotonic_source import PRIVATE, inputs, read
from numba import njit
from recalibrate import FIELDS, PRIOR, WINDOW

METHODS = ("iso_pool", "iso_site", "iso_clock")
GRID = np.linspace(0, 1, 101)


@njit(cache=True)
def pav(numerator, denominator):
    """Weighted least-squares isotonic fit by pooling adjacent violations."""
    s = numerator.copy()
    w = denominator.copy()
    first = np.empty(len(s), np.int64)
    k = -1
    for i in range(len(s)):
        k += 1
        first[k] = i
        s[k], w[k] = numerator[i], denominator[i]
        assert w[k] > 0
        while k and s[k - 1] * w[k] > s[k] * w[k - 1]:
            s[k - 1] += s[k]
            w[k - 1] += w[k]
            k -= 1
    z = np.empty(len(s))
    end = len(s)
    for j in range(k, -1, -1):
        z[first[j] : end] = s[j] / w[j]
        end = first[j]
    return z


@njit(cache=True)
def cdf_fit(data, p, prior):
    # For threshold z in [q_k,q_{k+1}], the event Y<=z holds over precisely
    # max(0, q_{k+1}-max(q_k,Y)) of that interval. Width is its CRPS weight.
    n = data[0, -1]
    if n < 0.5:
        return np.arange(len(p), dtype=np.float64)
    mid = (p[:-1] + p[1:]) * 0.5
    width = np.maximum(0.0, data[0, :-1])
    successes = np.minimum(width, np.maximum(data[1, :-1], 0.0))
    penalty = width * prior / n + 1e-10
    fitted = pav(successes + penalty * mid, width + penalty)
    # Anchor the CDF at 0 and 1. Break flat stretches only for numerical inversion.
    xp = np.empty(len(p) + 1)
    fp = np.empty_like(xp)
    xp[0] = fp[0] = 0.0
    xp[-1] = fp[-1] = 1.0
    xp[1:-1] = fitted * (1 - 1e-9) + 1e-9 * mid
    fp[1:-1] = mid
    return np.interp(np.interp(p, xp, fp), p, np.arange(len(p), dtype=np.float64))


@njit(cache=True)
def corrections(total, p):
    sites = len(total)
    maps = np.empty((3, sites, 7, 4, len(p)))
    for d in range(7):
        pool = cdf_fit(total[:, d].sum(axis=0).sum(axis=0), p, PRIOR * 48 * sites)
        for i in range(sites):
            local = cdf_fit(total[i, d].sum(axis=0), p, PRIOR * 48)
            for c in range(4):
                maps[0, i, d, c] = pool
                maps[1, i, d, c] = local
                maps[2, i, d, c] = cdf_fit(total[i, d, c], p, PRIOR * 12)
    return maps


@njit(cache=True)
def event_probability(x, p, thr):
    k = np.searchsorted(x, thr, side="right")
    if k == len(x):
        return 0.0
    if k == 0:
        return 1.0
    return 1.0 - p[k - 1] - (p[k] - p[k - 1]) * (thr - x[k - 1]) / (x[k] - x[k - 1])


@njit(cache=True)
def contribution(q, p, obs, threshold, slot, counts):
    n = q.shape[0]
    days = np.zeros((n, 7, 4, 2, len(p)))
    frequency = np.zeros_like(counts)
    event_loss = np.zeros((n, 7, 3))
    for d in range(7):
        # Separate binary problem. Prior proportional to historical occupancy
        # of each 1% bin plus an identity pseudo-observation even for empty bins.
        all_count = counts[d, 0].sum()
        w = 1.0 + counts[d, 0] * (14 * 48 * n / max(1.0, all_count))
        fitted = pav(counts[d, 1] + w * GRID, counts[d, 0] + w)
        for i in range(n):
            for h in range(d * 48, d * 48 + 48):
                y = obs[i, h]
                if not np.isfinite(y):
                    continue
                x = q[i, h]
                c = ((slot + h) % 48) // 12
                cell = days[i, d, c]
                cell[0, -1] += 1
                for j in range(len(p) - 1):
                    cell[0, j] += float(x[j + 1]) - float(x[j])
                    cell[1, j] += max(0.0, x[j + 1] - max(x[j], y))
                a = max(0.0, min(1.0, event_probability(x, p, threshold[i])))
                k = min(100, int(100 * a + 0.5))
                event = int(y > threshold[i])
                frequency[d, 0, k] += 1
                frequency[d, 1, k] += event
                lo = min(99, int(100 * a))
                adjusted = fitted[lo] + (100 * a - lo) * (fitted[lo + 1] - fitted[lo])
                event_loss[i, d, 0] += (a - event) ** 2
                event_loss[i, d, 1] += (adjusted - event) ** 2
                event_loss[i, d, 2] += adjusted
    return days, frequency, event_loss


def observation(a, u, length=336):
    first, stop = a["split"][-2:]
    idx = u + np.arange(length)
    t = idx.clip(max=stop - 1)
    valid = (idx >= first) & (idx < stop) & (a["clock"][t] == a["clock"][u - 1])
    assert (a["utc"][t[valid]] == a["utc"][u] + (idx[valid] - u) * HALF).all()
    return (np.where(valid[:, None] & a["ok"][u], a["y"][t], np.nan) / a["scale"]).T


def update(total, counts, days, freq, origins, k, left, right):
    u = origins[k]
    for d in range(7):
        limit = u - 48 * (d + 1)
        while right[d] < k and origins[right[d]] <= limit:
            i = right[d]
            total[:, d] += days[i][:, d]
            counts[d] += freq[i][d]
            right[d] += 1
        while left[d] < right[d] and origins[left[d]] <= limit - 48 * WINDOW:
            i = left[d]
            total[:, d] -= days[i][:, d]
            counts[d] -= freq[i][d]
            left[d] += 1
    for i in range(k):
        if i >= min(left):
            break
        days[i] = freq[i] = None


def evaluate(key, offset=0, source=None):
    target = PRIVATE / "isotonic" / f"{key}_{offset:02d}.npz"
    if target.exists():
        return
    start = time.monotonic()
    a, p, ref = inputs(key, offset)
    origins = a["anchors"] + offset
    ids = (origins - origins[0]) // (14 * 48)
    tr, te = a["split"][:2]
    threshold = np.nanquantile(a["y"][tr:te], 0.95, axis=0) / a["scale"]
    q = read(key, offset, a, p) if source is None else source
    total = np.zeros((len(threshold), 7, 4, 2, len(p)))
    counts = np.zeros((7, 2, len(GRID)))
    days, freq = [], []
    left, right = [0] * 7, [0] * 7
    blocks = np.zeros((3, *ref.shape))
    event = np.zeros((*ref.shape[:-1], 3))
    ranks = np.zeros((3, 7, len(p) + 1), np.int64)
    support = np.zeros((len(origins), 7), np.int64)
    for k, u in enumerate(origins):
        update(total, counts, days, freq, origins, k, left, right)
        support[k] = counts[:, 0].sum(1)
        maps = corrections(total, p)
        assert np.all(np.diff(maps, axis=-1) >= -1e-9)
        obs = observation(a, u)
        scores = score_conditional(q[k], p, obs, threshold, u % 48, maps, ranks)
        blocks[:, ids[k]] += scores
        delta, hits, loss = contribution(q[k], p, obs, threshold, u % 48, counts)
        days.append(delta)
        freq.append(hits)
        event[ids[k]] += loss
        if k % 100 == 99:
            print(key, "isotonic", k + 1, round(time.monotonic() - start, 1), flush=True)
    for x in blocks:
        np.testing.assert_array_equal(x[..., 0], ref[..., 0])
    np.testing.assert_allclose(event[..., 0], ref[..., 9], rtol=1e-5, atol=2e-6)
    assert np.isfinite(blocks).all() and np.all(ranks.sum((1, 2)) == ref[..., 0].sum())
    from recalibrate import ROOT

    with np.load(ROOT / target.name) as f:
        np.testing.assert_array_equal(support, f["support"])
    save(
        target,
        blocks=blocks,
        ranks=ranks,
        event=event,
        levels=p,
        anchors=a["anchors"],
        offset=offset,
        methods=METHODS,
        fields=FIELDS,
        split=a["split"],
        support=support,
    )
    z = blocks.sum((1, 3))
    print(
        key,
        "complete",
        int(ref[..., 0].sum()),
        "CRPS",
        100 * (z[:, :, 1] / z[:, :, 0]).mean(1),
        flush=True,
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key")
    parser.add_argument("--offset", type=int, default=0)
    evaluate(**vars(parser.parse_args()))

"""Score one set of marginal forecasts once, then reuse it for all six policies."""

import numpy as np
from grid import HALF, SCHEDULE, H, P
from numba import njit

METRICS = [
    "n",
    "crps",
    "mae",
    "bias",
    "cover80",
    "width80",
    "tail95",
    "brier95",
    "event95",
    "p95",
    "cover50",
    "cover90",
    "square",
]
BINS = np.array([0, 2, 6, 12, 24, 48, 96, 144, 192, 240, 288, 336])
# columns 0..10 elapsed, 11..17 the seven complete local dates after the decision
L = len(BINS) - 1
N = len(METRICS)


@njit(cache=True)
def exact(q, p, y, t):
    """CRPS and threshold-weighted CRPS at t, integral under linear Q, flat tails."""
    a = q[0]
    lo = 0.0
    v = y * 0.5
    w = max(y, t) * 0.5
    hit = 0.0
    for i in range(len(p) + 1):
        hi = p[i] if i < len(p) else 1.0
        b = q[i] if i < len(p) else a
        rise = b - a
        width = hi - lo
        if b <= y:
            pos = 0.0
        elif a >= y:
            pos = (a + b) * 0.5 - y
        else:
            pos = (b - y) ** 2 / (2 * rise)
        v += width * (pos - a * (lo + width * 0.5) - rise * (lo * 0.5 + width / 3.0))
        if b <= t:
            w -= width * t * (lo + width * 0.5)
        else:
            cut = lo if a >= t else lo + width * (t - a) / rise
            w -= (cut - lo) * t * (cut + lo) * 0.5
            lower = max(t, a)
            r = hi - cut
            z = max(y, t)
            pos = (
                0.0
                if b <= z
                else ((lower + b) * 0.5 - z if lower >= z else (b - z) ** 2 / (2 * (b - lower)))
            )
            w += r * (pos - lower * (cut + r * 0.5) - (b - lower) * (cut * 0.5 + r / 3.0))
            hit += r
        a, lo = b, hi
    return max(0.0, 2 * v), max(0.0, 2 * w), hit


@njit(cache=True)
def calc(obs, q, p, eligible, thresh, reg, decision):
    # q[origin,site,step,probability]. All lead offsets start at the next interval.
    count = q.shape[1]
    result = np.zeros((count, 6, L + 7, N), np.float64)
    reliability = np.zeros((6, L + 7, len(p)), np.int32)
    detail = np.zeros((6, 7, 30, 6), np.float64)
    trace = np.zeros((6, 336, 6), np.float64)
    losses = np.zeros((48, 384, N), np.float64)
    ranks = np.zeros((48, 384), np.int32)
    cuts = np.array(
        [np.searchsorted(p, alpha) for alpha in [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]]
    )
    for site in range(count):
        for u in range(48):
            if not eligible[site, u]:
                continue
            for h in range(383 - u):
                y = obs[u + h, site]
                if not np.isfinite(y):
                    continue
                x = q[u, site, h]
                if not np.isfinite(x[0]):
                    continue
                crps, tail, pr = exact(x, p, y, thresh[site])
                a = losses[u, h]
                a[0], a[1] = 1.0, crps
                e = x[cuts[3]] - y
                a[2], a[3] = abs(e), e
                a[4] = int(x[cuts[1]] <= y <= x[cuts[5]])
                a[5] = x[cuts[5]] - x[cuts[1]]
                a[6] = tail
                a[7] = (pr - int(y > thresh[site])) ** 2
                a[8] = int(y > thresh[site])
                a[9] = pr
                a[10] = int(x[cuts[2]] <= y <= x[cuts[4]])
                a[11] = int(x[cuts[0]] <= y <= x[cuts[6]])
                a[12] = e * e
                ranks[u, h] = np.searchsorted(x, y)
        for d in range(48):
            if decision >= 0 and d != decision:
                continue
            for i, c in enumerate(SCHEDULE):
                u = d // c * c
                for h in range(336):
                    k = h + d - u
                    a = losses[u, k]
                    if not a[0]:
                        continue
                    b = np.searchsorted(BINS, h, side="right") - 1
                    for j in range(N):
                        result[site, i, b, j] += a[j]
                    rank = ranks[u, k]
                    if rank < len(p):
                        reliability[i, b, rank] += 1
                    for j in range(6):
                        trace[i, h, j] += a[j]
                    for s in range(reg.shape[2]):
                        g = reg[d + h, site, s]
                        if g >= 0:
                            for j in range(6):
                                detail[i, h // 48, g, j] += a[j]
        # At 16:30 all schedules have just refreshed. Score these cases separately.
        for h in range(15, 351):
            a = losses[0, h]
            if a[0]:
                b = L + (h - 15) // 48
                for j in range(N):
                    result[site, 0, b, j] += a[j]
                rank = ranks[0, h]
                if rank < len(p):
                    reliability[0, b, rank] += 1
        losses[:, :, :] = 0
    return (
        result.astype(np.float32),
        reliability,
        detail.astype(np.float32),
        trace.astype(np.float32),
    )


def prepare(a):
    tr, te = a["split"][:2]
    a["thr"] = np.nanquantile(a["y"][tr:te], 0.95, axis=0) / a["scale"]
    # Fixed retrospective stratifiers, never inputs to fitted models here.
    t = np.flatnonzero(a["holiday"])
    a["proximity"] = np.minimum.reduce(
        [abs(np.arange(len(a["day"])) // 48 - x // 48) for x in t[::48]]
    )
    return a


def targets(a, b, count):
    i = np.arange(b, b + H)
    start, stop = a["split"][-2:]
    t = i.clip(max=stop - 1)
    valid = (i >= start) & (i < stop) & (a["clock"][t] == a["clock"][b - 1])
    assert np.all(a["utc"][i[valid]] == a["utc"][b] + (i[valid] - b) * HALF)
    obs = np.where(valid[:, None], a["y"][t], np.nan)
    ok = a["ok"][b : b + 48].T.copy()
    # Restrict to the same decision/target/site for all schedules.
    for d in range(48):
        assert np.all((d // SCHEDULE * SCHEDULE) <= d)
    obs /= a["scale"]
    reg = np.full((H, count, 5), -1, dtype=np.int8)
    reg[:, :, 0] = a["weekday"][t, None]
    reg[:, :, 1] = 7 + np.minimum(a["proximity"][t, None], 3)
    reg[:, :, 2] = 11 + a["month"][t, None] % 12 // 3
    if "regime" in a:
        reg[:, :, 3] = a["regime"][t // 48]
    reg[:, :, 4] = 20 + a["service"]
    return obs, ok, reg


def evaluate(a, b, q, p=P, decision=-1):
    assert q.shape == (48, len(a["scale"]), 384, len(p))
    assert np.allclose(p[[len(p) // 2]], [0.5])
    assert all(v in p for v in [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
    obs, ok, reg = targets(a, b, q.shape[1])
    # Intersection of the six update policies per decision. Replace by the
    # conservative all-48 filter for case identities independent of model.
    ok[:] = ok.all(1)[:, None]
    return dict(
        zip(
            ("scores", "rank", "regime", "lead"),
            calc(obs, q, p, ok, a["thr"], reg, decision),
            strict=True,
        )
    )


def smoke():
    from grid import load
    from lag_forecast import score_shift

    a = prepare(load("main"))
    rng = np.random.default_rng(42)
    q = np.sort(rng.uniform(0, 3, size=(10, 15, len(P))).astype("f"), axis=2)
    y = rng.uniform(0, 4, size=q.shape[:2])
    ref = score_shift(y, q, P, np.zeros_like(y), np.ones_like(y))
    for ix in np.ndindex(y.shape):
        v, w, p = exact(q[ix].astype(float), P, y[ix], 1.0)
        assert abs(v - ref[ix]) < 1e-6 and 0 <= w <= v + 1e-6 and 0 <= p <= 1
    assert np.allclose(exact(np.ones(len(P)), P, 3.0, 2.0), [2, 1, 0])
    q = np.zeros((48, 1, H, len(P)), "f")
    q[:, :, :, :] = np.arange(48)[:, None, None, None]
    obs = np.zeros((H, 1))
    s, *_ = calc(obs, q, P, np.ones((1, 48), bool), np.ones(1), np.zeros((H, 1, 1), np.int8), -1)
    for i, c in enumerate(SCHEDULE):
        np.testing.assert_allclose(s[0, i, :L, 1] / s[0, i, :L, 0], (48 - c) * 0.5)
        assert s[0, i, :L, 0].sum() == 48 * 336
    for date in ["2025-10-26", "2026-03-29"]:
        i = np.where(a["day"] == np.datetime64(date, "ns").astype(int))[0][0]
        b = i - 63
        obs, _, _ = targets(a, b, 77)
        assert np.isfinite(obs[:63]).any() and np.isnan(obs[63:]).all()
    print("PASS exact CRPS, weighted CRPS, refresh ages, DST, all 336 elapsed leads")


if __name__ == "__main__":
    smoke()

"""Coherent adjacent extrema on a common grid. CPU only. See PROJECTION.md."""

import numpy as np
from numba import njit


@njit
def _cdf(q, probability, lower, width, row):
    i = 0
    for k in range(len(row)):
        t = lower + (k + 0.5) * width
        while i < len(q) and q[i] <= t:
            i += 1
        if not i:
            row[k] = 0.0
        elif i == len(q):
            row[k] = 1.0
        else:
            row[k] = probability[i - 1] + (probability[i] - probability[i - 1]) * (
                (t - q[i - 1]) / (q[i] - q[i - 1])
            )


@njit
def _grid(q, maximum, minimum, lev, a, bins):
    n, h, _ = q.shape
    x = np.empty((n, 3 * h - 2, bins))
    grid = np.empty((n, bins + 1))
    for b in range(n):
        low = min(q[b, :, 0].min(), maximum[b, :, 0].min(), minimum[b, :, 0].min()) * 1.0
        high = max(q[b, :, -1].max(), maximum[b, :, -1].max(), minimum[b, :, -1].max()) * 1.0
        width = (high - low) / bins
        if width == 0.0:
            width = max(1.0, abs(low)) * 1e-8
        for k in range(bins + 1):
            grid[b, k] = low + k * width
        for i in range(h):
            _cdf(q[b, i], lev, low, width, x[b, i])
        for i in range(h - 1):
            _cdf(maximum[b, i], a, low, width, x[b, h + i])
            _cdf(minimum[b, i], a, low, width, x[b, 2 * h - 1 + i])
    return x, grid


@njit
def _repair(x, y, h):
    # Preserve the marginals, repair each maximum/minimum pair from left to right.
    y[:h] = x[:h]
    for i in range(h - 1):
        m = h + i
        s = 2 * h - 1 + i
        last_z = 0.0
        last_u = 0.0
        for k in range(x.shape[1]):
            r = x[i, k]
            t = x[i + 1, k]
            both = r + t
            z = (x[m, k] + both - x[s, k]) * 0.5
            z = min(max(z, last_z, both - 1.0), r, t, both - last_u)
            y[m, k] = last_z = z
            y[s, k] = last_u = both - z


@njit
def _certificate(raw, y, h):
    # Exact maximum of <raw-y, b-y> over all grid trajectories b, in O(h*bins).
    n, bins = raw.shape
    w = np.zeros((n, bins + 1))
    energy = 0.0
    center = 0.0
    for i in range(n):
        for k in range(bins - 1, -1, -1):
            d = raw[i, k] - y[i, k]
            energy += d * d
            center += d * y[i, k]
            w[i, k] = w[i, k + 1] + d
    value = w[0].copy()
    new = np.empty_like(value)
    for i in range(h - 1):
        m = h + i
        s = 2 * h - 1 + i
        best = -np.inf
        for j in range(bins + 1):
            best = max(best, value[j] + w[s, j])
            new[j] = best + w[m, j]
        best = -np.inf
        for j in range(bins, -1, -1):
            best = max(best, value[j] + w[m, j])
            new[j] = max(new[j], best + w[s, j]) + w[i + 1, j]
        value, new = new, value
    return energy, 2 * (value.max() - center)


@njit
def _solve(raw, sweeps):
    n, bins = raw.shape
    h = (n + 2) // 3
    x = raw.copy()
    fit = raw.copy()
    affine = np.zeros((h - 1, 3, bins))
    isotone = np.zeros_like(x)
    mean = np.empty(bins)
    count = np.empty(bins, np.int64)
    energy = gap = 0.0
    for step in range(1, max(sweeps, 4096) + 1):
        # The three mutually orthogonal directions have squared norm 4.
        for i in range(h - 1):
            m = h + i
            s = 2 * h - 1 + i
            for k in range(bins):
                x0 = x[i, k]
                x1 = x[i + 1, k]
                z = x[m, k]
                u = x[s, k]
                prev_a = affine[i, 0, k]
                prev_b = affine[i, 1, k]
                prev_c = affine[i, 2, k]
                a = (x0 + x1 - z - u) * 0.25
                b = max(-prev_b, (x0 - x1 + z - u) * 0.25)
                c = max(-prev_c, (x1 - x0 + z - u) * 0.25)
                affine[i, 0, k] = prev_a + a
                affine[i, 1, k] = prev_b + b
                affine[i, 2, k] = prev_c + c
                x[i, k] = x0 - a - b + c
                x[i + 1, k] = x1 - a + b - c
                x[m, k] = z + a - b - c
                x[s, k] = u + a + b + c
        for i in range(n):
            pos = 0
            for k in range(bins):
                a = x[i, k] + isotone[i, k]
                isotone[i, k] = a
                mean[pos] = a
                count[pos] = 1
                while pos > 0 and mean[pos - 1] > mean[pos]:
                    size = count[pos - 1] + count[pos]
                    mean[pos - 1] = (mean[pos - 1] * count[pos - 1] + mean[pos] * count[pos]) / size
                    count[pos - 1] = size
                    pos -= 1
                pos += 1
            k = 0
            for j in range(pos):
                a = max(0.0, min(1.0, mean[j]))
                for _ in range(count[j]):
                    x[i, k] = a
                    isotone[i, k] -= a
                    k += 1
        if step == sweeps or (step > sweeps and step & (step - 1) == 0):
            _repair(x, fit, h)
            energy, gap = _certificate(raw, fit, h)
            if gap < max(2e-12, energy * 1e-4):
                return fit, energy, gap, step
    return fit, energy, gap, step


@njit
def _batch(raw, sweeps):
    n = len(raw)
    out = np.empty_like(raw)
    info = np.empty((n, 3))
    for i in range(n):
        x, energy, gap, steps = _solve(raw[i], sweeps)
        out[i] = x
        info[i, 0] = energy
        info[i, 1] = gap
        info[i, 2] = steps
    return out, info


def project(q, agg, masks, levels, agg_levels, bins=32, sweeps=16):
    """Project onto common marginals and adjacent extrema. No target data used.

    The first H CDF rows are step forecasts, the next H-1 adjacent maxima,
    and the last H-1 adjacent minima. CDFs have values on [grid[k],grid[k+1]).
    All arrays begin with a case dimension. grid holds all bins+1 support values.
    """
    assert q.ndim == 3 and q.shape[1] >= 2 and q.shape[0] == agg.shape[0]
    h = q.shape[1]
    ix = []
    for j in range(h - 1):
        p = np.flatnonzero(
            masks[:, j].astype(bool) & masks[:, j + 1].astype(bool) & (masks.sum(1) == 2)
        )
        if not len(p):
            raise ValueError(f"Missing adjacent mask {j}")
        ix.append(p[0])
    mx = agg[:, ix, 1]
    mn = agg[:, ix, 2]
    for z in (q, mx, mn):
        if not np.isfinite(z).all() or not (np.diff(z, axis=2) >= 0).all():
            raise ValueError("Nonfinite or crossed quantiles")
    raw, grid = _grid(
        q, mx, mn, np.asarray(levels, dtype=float), np.asarray(agg_levels, dtype=float), bins
    )
    fit, info = _batch(raw, sweeps)
    x = fit[:, :h]
    m = fit[:, h : 2 * h - 1]
    s = fit[:, 2 * h - 1 :]
    violation = max(
        -fit.min(),
        fit.max() - 1.0,
        -np.diff(fit, axis=2).min(),
        (m - np.minimum(x[:, 1:], x[:, :-1])).max(),
        np.abs(x[:, 1:] + x[:, :-1] - m - s).max(),
    )
    assert violation < 1e-10
    assert (info[:, 1] >= -1e-10).all() and (info[:, 0] >= info[:, 1] - 1e-10).all()
    return dict(raw=raw, fit=fit, grid=grid, info=info, violation=violation)


def score(result, y):
    """Exact continuous CRPS of the discrete laws at unrounded observations."""
    h = y.shape[1]
    truth = np.column_stack([y, np.maximum(y[:, 1:], y[:, :-1]), np.minimum(y[:, 1:], y[:, :-1])])
    g = result["grid"]
    w = np.diff(g, axis=1)[:, None, :]
    upper_length = np.clip(g[:, None, 1:] - truth[:, :, None], 0.0, w)
    tail = np.maximum(g[:, 0, None] - truth, 0.0) + np.maximum(truth - g[:, -1, None], 0.0)

    def losses(p):
        return tail + (p * p * (w - upper_length) + (1 - p) ** 2 * upper_length).sum(2)

    raw = losses(result["raw"])
    fit = losses(result["fit"])
    audit = result["info"][:, :2] * (g[:, -1:] - g[:, :1]) / result["raw"].shape[2]
    assert np.all((raw - fit).sum(1) >= audit[:, 0] - audit[:, 1] - 1e-9 * (1 + raw.sum(1)))
    out = {}
    for name, col in [
        ("marginal", slice(0, h)),
        ("maximum", slice(h, 2 * h - 1)),
        ("minimum", slice(2 * h - 1, None)),
        ("combined", slice(None)),
    ]:
        out[name + "_raw"] = raw[:, col].mean(1)
        out[name + "_fit"] = fit[:, col].mean(1)
    out["certificate"] = (audit[:, 0] - audit[:, 1]) / raw.shape[1]
    return out


@njit
def coupling(x, y, z, tie_fraction=0.5, order=0):
    """One exact joint probability table from CDF(X), CDF(Y), CDF(max).
    Each input omits the final value 1. tie_fraction varies the diagonal mass.
    """
    K = len(x) + 1
    J = np.zeros((K, K))
    px = np.zeros(K)
    py = np.zeros(K)
    xx = yy = zz = 0.0
    for k in range(K):
        X = 1.0 if k == K - 1 else x[k]
        Y = 1.0 if k == K - 1 else y[k]
        Z = 1.0 if k == K - 1 else z[k]
        A = max(0.0, X - xx)
        B = max(0.0, Y - yy)
        R = max(0.0, Z - zz)
        U = max(0.0, xx - zz)
        V = max(0.0, yy - zz)
        # a = P(X < k,Y = k), b = P(X = k,Y < k), c = P(X=Y=k)
        amin = max(0.0, R - A)
        bmin = max(0.0, R - B)
        amax = min(U, B)
        bmax = min(V, A)
        assert amin <= amax + 1e-10 and bmin <= bmax + 1e-10
        non_ties = (1 - tie_fraction) * min(R, amax + bmax) + tie_fraction * (amin + bmin)
        a = max(0.0, 0.5 * (max(amin, non_ties - bmax) + min(amax, non_ties - bmin)))
        b = max(0.0, non_ties - a)
        c = max(0.0, R - a - b)
        J[k, k] = c
        # Reserve the new mass before reducing the remaining requests a and b.
        px[k] = max(0.0, A - b - c)
        py[k] = max(0.0, B - a - c)
        if order != 0:
            for j0 in range(k):
                j = j0 if order == 1 else k - 1 - j0
                J[j, k] = min(a, px[j])
                J[k, j] = min(b, py[j])
                px[j] -= J[j, k]
                py[j] -= J[k, j]
                a = max(0.0, a - J[j, k])
                b = max(0.0, b - J[k, j])
        elif a > 1e-14 or b > 1e-14:
            solve_a = min(1.0, a / max(U, 1e-16))
            solve_b = min(1.0, b / max(V, 1e-16))
            for j in range(k):
                J[j, k] = px[j] * solve_a
                J[k, j] = py[j] * solve_b
                px[j] -= J[j, k]
                py[j] -= J[k, j]
        xx = X
        yy = Y
        zz = Z
    return J


@njit
def increment_coupling(x, y, z, target):
    # Optimise a convex mixture of five valid couplings, using only
    # the forecast of the absolute increment, not a realised increment.
    K = len(x) + 1
    choices = np.empty((5, K, K))
    choices[0] = coupling(x, y, z, 0.5, 0)
    for i in range(4):
        choices[i + 1] = coupling(x, y, z, float(i % 2), 1 if i < 2 else -1)
    c = np.zeros((5, K))
    for k in range(5):
        for i in range(K):
            for j in range(K):
                c[k, abs(i - j)] += choices[k, i, j]
        for j in range(1, K):
            c[k, j] += c[k, j - 1]
    weight = np.zeros(5)
    weight[0] = 1.0
    current = c[0].copy()
    for _ in range(12):
        # Greedy line search to the best single vertex.
        best = 0.0
        index = 0
        amount = 0.0
        for j in range(5):
            n = d = 0.0
            for k in range(K - 1):
                a = c[j, k] - current[k]
                n += a * (target[k] - current[k])
                d += a * a
            alpha = min(1.0, max(0.0, n / max(d, 1e-16)))
            gain = alpha * (2 * n - alpha * d)
            if gain > best:
                best, index, amount = gain, j, alpha
        if best < 1e-14:
            break
        for k in range(K - 1):
            current[k] += amount * (c[index, k] - current[k])
        for k in range(5):
            weight[k] *= 1 - amount
        weight[index] += amount
    J = np.zeros((K, K))
    for k in range(5):
        if weight[k] > 0:
            for i in range(K):
                for j in range(K):
                    J[i, j] += weight[k] * choices[k, i, j]
    return J


@njit
def _sample(fit, grid, n, uniform, tie_fraction, inc):
    B, k, bins = fit.shape
    h = (k + 2) // 3
    K = bins + 1
    paths = np.empty((B, n, h))
    index = np.empty(n, np.int64)
    count = np.empty(K, np.int64)
    event = np.empty(K, np.int64)
    for i in range(B):
        u = uniform[i, 0, 0]
        a = 0
        for r in range(n):
            while a < bins and (r + u) / n >= fit[i, 0, a]:
                a += 1
            index[r] = a
            paths[i, r, 0] = grid[i, a]
        for j in range(1, h):
            if len(inc):
                table = increment_coupling(
                    fit[i, j - 1], fit[i, j], fit[i, h + j - 1], inc[i, j - 1]
                )
            else:
                table = coupling(fit[i, j - 1], fit[i, j], fit[i, h + j - 1], tie_fraction)
            count[:] = 0
            event[:] = 0
            for r in range(n):
                count[index[r]] += 1
            for k0 in range(K):
                if count[k0]:
                    for k1 in range(1, K):
                        table[k0, k1] += table[k0, k1 - 1]
            for r in range(n):
                a = index[r]
                offset = uniform[i, j, a] * n
                # A random cyclic offset keeps each trajectory conditionally uniform.
                p = ((event[a] * 1.0 / count[a] + offset) % 1.0) * table[a, K - 1]
                b = 0
                while b < bins and table[a, b] <= p:
                    b += 1
                event[a] += 1
                index[r] = b
                paths[i, r, j] = grid[i, b]
    return paths


def sample_paths(result, n=32, seed=18, tie_fraction=0.5, inc_q=None, inc_levels=None):
    """Generate stratified Markov paths. The finite sample has no score guarantee."""
    assert 0.0 <= tie_fraction <= 1.0 and n > 0
    rng = np.random.default_rng(seed)
    fit = result["fit"]
    B, k, bins = fit.shape
    h = (k + 2) // 3
    u = rng.random((B, h, bins + 1))
    inc = np.empty((0, 0, 0))
    if inc_q is not None:
        assert inc_q.shape == (B, h - 1, len(inc_levels))
        inc = _increments(result["grid"], np.sort(inc_q, axis=2), inc_levels)
    paths = _sample(fit, result["grid"], n, u, tie_fraction, inc)
    return paths[np.arange(B)[:, None], rng.permuted(np.broadcast_to(np.arange(n), (B, n)), axis=1)]


@njit
def _increments(grid, inc, levels):
    n, h, _ = inc.shape
    bins = grid.shape[1] - 1
    d = np.empty((n, h, bins))
    for i in range(n):
        for t in range(h):
            _cdf(inc[i, t], levels, 0.0, grid[i, 1] - grid[i, 0], d[i, t])
    return d

"""CPU quantile completions. All inputs end at issue time or are model forecasts.

See BASELINES.md for data conventions, sources and choices made where the papers
do not fully specify the implementation. All outputs have shape (batch, n, horizon).
"""

import math

import numpy as np
from numpy.polynomial.hermite_e import hermegauss, hermevander
from scipy.special import ndtr, ndtri, stdtr

GRID = np.r_[0.01, np.arange(1, 20) / 20, 0.99]
ZGRID = ndtri(GRID)
AR_GRID = (0, 0.3, 0.5, 0.65, 0.75, 0.82, 0.88, 0.92, 0.95, 0.97, 0.985, 0.995)
GH_X, GH_W = hermegauss(64)
GH_W /= np.sqrt(2 * np.pi)
HE = hermevander(GH_X, 12)[:, 1:] / np.sqrt([float(math.factorial(k)) for k in range(1, 13)])
HE *= GH_W[:, None]


def _grid(levels):
    p = np.asarray(levels, dtype=float)
    if p.ndim != 1 or len(p) < 2 or not (np.diff(p) > 0).all() or not (0 < p[0] < p[-1] < 1):
        raise ValueError("Expected strictly increasing probabilities in (0,1).")
    return p


def _linear(y, x, u, *, clamp=False):
    """Last axis interpolation. u may be common or vary with each input."""
    i = np.clip(np.searchsorted(x, u) - 1, 0, len(x) - 2)
    w = (u - x[i]) / (x[i + 1] - x[i])
    if clamp:
        np.clip(w, 0, 1, out=w)
    if i.ndim == 1:
        a, b = np.take(y, i, axis=-1), np.take(y, i + 1, axis=-1)
    else:
        a = np.take_along_axis(y, i, axis=-1)
        b = np.take_along_axis(y, i + 1, axis=-1)
    return a + (b - a) * w


def normal_grid(q, levels):
    """Project ordered knots to the 21 levels of Ask Twice in normal scores."""
    return np.sort(_linear(np.asarray(q, dtype=float), ndtri(_grid(levels)), ZGRID), axis=-1)


def robust_width(q):
    # GRID indices 15,18,19 correspond to 0.75,0.90,0.95.
    ix = np.array([15, 18, 19])
    return ((q[..., ix] - q[..., 20 - ix]) / (2 * ZGRID[ix])).mean(-1)


def adjacent_target(q, d):
    """Correlation targets of successive future steps. The first increment is unused."""
    s = robust_width(q)
    a, b, c = s[:, :-1], s[:, 1:], robust_width(d[:, 1:])
    scale = np.maximum(np.maximum(a, b), c)
    scale[scale == 0] = 1
    a, b, c = a / scale, b / scale, c / scale
    return np.clip((a * a + b * b - c * c) / (2 * a * b + 1e-9), -0.99, 0.999)


def calibrate(q, target):
    """Invert the truncated Hermite series for Gaussian copula calibration."""
    # Subtract a location before quadrature to avoid cancellation for nearly constant margins.
    f = _linear(q - q[..., 10:11], ZGRID, GH_X)
    f -= (f @ GH_W)[..., None]
    std = np.sqrt((f * f) @ GH_W)
    coeff = (f @ HE) / np.where(std > 0, std, 1)[..., None]
    cross = coeff[:, :-1] * coeff[:, 1:]
    constant = std == 0

    def kappa(r):
        z = cross[..., -1]
        for j in range(10, -1, -1):
            z = z * r + cross[..., j]
        return z * r

    goal = np.clip(target, kappa(-0.99), kappa(0.999))
    left = np.where(goal < 0, -0.99, 0.0)
    right = np.where(goal < 0, 0.0, 0.999)
    for _ in range(20):
        mid = (left + right) * 0.5
        below = kappa(mid) < goal
        left = np.where(below, mid, left)
        right = np.where(below, right, mid)
    out = np.where(goal == 0, 0.0, 0.5 * (left + right))
    return np.where(constant[:, :-1] | constant[:, 1:], target, out)


def history_rho(ctx):
    """Pearson correlation of the lagged vectors using adjacent observed pairs."""
    ctx = np.asarray(ctx, dtype=float)
    pair = np.isfinite(ctx[:, 1:]) & np.isfinite(ctx[:, :-1])
    n = pair.sum(1, keepdims=True)

    def center(v):
        a = np.where(pair, v, 0)
        return np.where(pair, a - a.sum(1, keepdims=True) / n.clip(1), 0)

    x, y = center(ctx[:, :-1]), center(ctx[:, 1:])
    den = np.sqrt((x * x).sum(1) * (y * y).sum(1))
    return np.divide((x * y).sum(1), den, out=np.zeros_like(den), where=den > 0).clip(-1, 1)


def ar_scores(eps, rho):
    """AR(1) scores, with alternatives of fixed, case-specific or edge-specific rho."""
    b, _, h = eps.shape
    r = np.asarray(rho, dtype=float)
    if r.ndim == 1:
        r = r[:, None]
    r = np.broadcast_to(r, (b, h - 1))
    a = np.sqrt(np.maximum(0, 1 - r * r))
    z = np.empty_like(eps)
    z[:, :, 0] = eps[:, :, 0]
    for i in range(1, h):
        z[:, :, i] = z[:, :, i - 1] * r[:, i - 1, None] + eps[:, :, i] * a[:, i - 1, None]
    return z


def iqf(q, levels, u):
    """Piecewise linear probability quantiles with two-knot exponential tails."""
    p = _grid(levels)
    u = np.clip(u, np.finfo(float).tiny, 1 - np.finfo(float).eps)
    z = _linear(q, p, u, clamp=True)
    left = (q[..., 1:2] - q[..., :1]) / np.log(p[1] / p[0])
    right = (q[..., -1:] - q[..., -2:-1]) / np.log((1 - p[-2]) / (1 - p[-1]))
    z += left * np.minimum(0, np.log(u / p[0]))
    z += right * np.maximum(0, np.log((1 - p[-1]) / (1 - u)))
    return z


def _ordered(values, keys):
    """Assign the sorted values on the last axis to the ranks of keys."""
    out = np.empty_like(values)
    np.put_along_axis(out, keys.argsort(axis=-1), values, axis=-1)
    return out


def _ranked(q, z):
    # q is (B,H,N), z and outputs are (B,N,H).
    return _ordered(q, z.swapaxes(1, 2)).swapaxes(1, 2)


def _cost(x, reference, masks, counts):
    """Squared quantile distance from the prescribed means, maxima and minima."""
    # The reference has axes (mask, batch, statistic, member). Keep members
    # contiguous for fast sorts. Most masks are pairs or contiguous intervals.
    v = np.ascontiguousarray(x.transpose(2, 0, 1))
    first = masks.argmax(1)
    last = masks.shape[1] - 1 - masks[:, ::-1].argmax(1)
    irregular = np.flatnonzero((counts > 2) & (last - first + 1 != counts))
    pairs = np.flatnonzero(counts == 2)
    depth = np.floor(np.log2(counts)).astype(int)
    depth[pairs] = 0
    depth[irregular] = -1
    bands = [np.flatnonzero(depth == k) for k in range(depth.max() + 1)]
    prefix = np.empty((len(v) + 1, *v.shape[1:]), dtype=v.dtype)
    prefix[0] = 0
    np.cumsum(v, axis=0, out=prefix[1:])
    pred = prefix[last + 1] - prefix[first]
    pred[pairs] = v[first[pairs]] + v[last[pairs]]
    for j in irregular:
        pred[j] = v[masks[j]].sum(0)
    pred.sort(axis=2)
    pred -= reference[:, :, 0]
    pred /= counts[:, None, None]
    cost = np.einsum("kbn,kbn->b", pred, pred)
    for k, op in enumerate((np.maximum, np.minimum), 1):
        block = v
        for power, ix in enumerate(bands):
            # Two overlapping power-of-two intervals cover any contiguous mask.
            width = 1 << power
            if len(ix):
                pred[ix] = op(block[first[ix]], block[last[ix] + 1 - width])
            if power + 1 < len(bands):
                block = op(block[:-width], block[width:])
        for j in irregular:
            pred[j] = op.reduce(v[masks[j]], axis=0)
        pred.sort(axis=2)
        pred -= reference[:, :, k]
        cost += np.einsum("kbn,kbn->b", pred, pred)
    return cost


def implied_ar(q, eps, reference, masks):
    """Use one common set of innovations across the twelve candidate AR coefficients."""
    counts = masks.sum(1)
    best = np.full(len(q), np.inf)
    out = np.empty_like(eps)
    chosen = np.empty(len(q))
    for rho in AR_GRID:
        draw = _ranked(q, ar_scores(eps, rho))
        cost = _cost(draw, reference, masks, counts)
        use = cost < best
        best[use] = cost[use]
        chosen[use] = rho
        out[use] = draw[use]
    return out, chosen


def daily_extrema(x, hi, lo):
    """Rank-match maxima and minima, cap inverted endpoints, preserve relative shape."""
    peak, trough = x.max(2), x.min(2)
    high = _ordered(hi, peak)
    low = np.minimum(high, _ordered(lo, trough))
    rel = (x - trough[:, :, None]) / np.maximum(1e-9, peak - trough)[:, :, None]
    return low[:, :, None] + rel * (high - low)[:, :, None]


def paths(ctx, q, qd, levels, agg=None, masks=None, agg_levels=None, *, n=32, seed=0, methods=None):
    """Return CPU path ensembles, each (B,n,H). Input conventions in BASELINES.md.

    ctx=(B,T) through the forecast issue. q,qd=(B,H,L) levels and signed differences
    with identical forecast dates. agg=(B,K,3,A) in sum,max,min order, masks=(K,H).
    The caller must omit all withheld masks. qd or agg may be None if not needed.
    """
    ctx = np.asarray(ctx, dtype=float)
    levels = _grid(levels)
    q = np.asarray(q, dtype=float)
    b, h, lq = q.shape
    if n < 1 or h < 1 or lq != len(levels) or ctx.ndim != 2 or len(ctx) != b:
        raise ValueError("Invalid input shape.")
    if not np.isfinite(q).all() or not np.isfinite(ctx).any(1).all():
        raise ValueError("Require finite forecasts and at least one observation per context.")
    available = {"baron", "baron_rank"}
    if qd is not None:
        available.update(["asktwice", "asktwice_rank"])
    if agg is not None:
        available.add("implied_ar")
        if masks is not None and np.asarray(masks).all(1).any():
            available.add("daily_extrema")
    wanted = available if methods is None else set(methods)
    if not wanted <= available:
        raise ValueError(f"Unknown method or missing input for {wanted - available}")
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((b, n, h))
    finite = np.where(np.isfinite(ctx), ctx, np.nan)
    lo, hi = np.nanmin(finite, 1), np.nanmax(finite, 1)
    span = hi - lo
    lower = (lo - 3 * span)[:, None, None]
    upper = (hi + 3 * span)[:, None, None]
    q21 = normal_grid(q, levels).clip(lower, upper)
    u = (np.arange(n) + 0.5) / n
    strat = _linear(np.sort(q, axis=-1), levels, u, clamp=True)
    output = {}
    if wanted & {"baron", "baron_rank"}:
        z = ar_scores(eps, history_rho(ctx))
        if "baron" in wanted:
            y = iqf(q21, GRID, ndtr(z.swapaxes(1, 2)))
            output["baron"] = y.clip(lower, upper).swapaxes(1, 2)
        if "baron_rank" in wanted:
            output["baron_rank"] = _ranked(strat, z)
    if wanted & {"asktwice", "asktwice_rank"}:
        if np.shape(qd) != q.shape or not np.isfinite(qd).all():
            raise ValueError("Signed increment quantiles must match the level forecast.")
        d = normal_grid(qd, levels)
        r = calibrate(q21, adjacent_target(q21, d))
        w = rng.chisquare(8, size=(b, n, 1)) / 8
        t = ar_scores(eps, r) / np.sqrt(w)
        if "asktwice" in wanted:
            s = ndtri(
                stdtr(8, t.swapaxes(1, 2)).clip(np.finfo(float).tiny, 1 - np.finfo(float).eps)
            )
            y = _linear(q21, ZGRID, s).clip(lower, upper)
            output["asktwice"] = y.swapaxes(1, 2)
        if "asktwice_rank" in wanted:
            output["asktwice_rank"] = _ranked(strat, t)
    if wanted & {"implied_ar", "daily_extrema"}:
        masks = np.asarray(masks, dtype=bool)
        al = _grid(agg_levels)
        a = np.asarray(agg, dtype=float)
        if masks.ndim != 2 or masks.shape[1] != h or not masks.any(1).all():
            raise ValueError("Use at least one step in each aggregate mask.")
        if a.shape != (b, len(masks), 3, len(al)) or not np.isfinite(a).all():
            raise ValueError("Aggregate quantiles must be finite values of shape (B,K,3,A).")
        reference = _linear(np.sort(a, axis=-1), al, u, clamp=True).swapaxes(0, 1)
        if "implied_ar" in wanted:
            output["implied_ar"] = implied_ar(strat, eps, reference, masks)[0]
        if "daily_extrema" in wanted:
            full = np.flatnonzero(masks.all(1))[0]
            x = _ranked(strat, ar_scores(eps, 0.9))
            output["daily_extrema"] = daily_extrema(x, reference[full, :, 1], reference[full, :, 2])
    return output

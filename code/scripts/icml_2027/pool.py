"""Site-local linear pools fitted by minimizing empirical CRPS."""

import numpy as np


def _crps(errors):
    """CRPS about zero via sorted draws, without a matrix of pairwise distances."""
    z = np.sort(errors, axis=-1)
    m = z.shape[-1]
    ranks = (2 * np.arange(m) + 1) / m
    return np.where(z < 0, -z * ranks, z * (2 - ranks)).mean(axis=-1)


def _gram(errors):
    """Integrated products of CDF errors, shape [date, target, model, model].

    The CRPS of a linear pool is w'Gw. Concatenating two equal-size samples
    yields their 50:50 mixture. Its CRPS identifies the cross term by
    polarization, using only two models' draws at a time.
    """
    n, t, k, _ = errors.shape
    gram = np.empty((n, t, k, k))
    for i in range(k):
        x = errors[:, :, i]
        gram[..., i, i] = _crps(x)
        for j in range(i):
            union = np.concatenate((x, errors[:, :, j]), axis=-1)
            cross = 2 * _crps(union) - 0.5 * (gram[..., i, i] + gram[..., j, j])
            gram[..., i, j] = gram[..., j, i] = cross
    return gram


def _simplex(gram):
    """Batched convex quadratic minimization on the probability simplex."""
    n, k, _ = gram.shape
    weights = np.full((n, k), 1 / k)
    if k == 1:
        return weights
    scale = abs(gram).max(axis=(1, 2))
    if k == 2:
        a, b, c = gram[:, 0, 0], gram[:, 0, 1], gram[:, 1, 1]
        curvature = a - 2 * b + c
        np.divide(c - b, curvature, out=weights[:, 0], where=curvature > 1e-12 * scale)
        weights[:, 0] = weights[:, 0].clip(0, 1)
        weights[:, 1] = 1 - weights[:, 0]
        return weights

    # Solve equality-constrained least squares on the current face. Step
    # toward its optimizer up to the first zero weight, or release a weight
    # if its reduced gradient violates the simplex optimality conditions.
    free = np.ones_like(weights, dtype=bool)
    rows = np.flatnonzero(scale > 0)
    for iteration in range(10 * k + 10):
        if not len(rows):
            return weights
        g = gram[rows] / scale[rows, None, None]
        active = free[rows]
        system = np.zeros((len(rows), k + 1, k + 1))
        system[:, :k, :k] = g * active[:, :, None] * active[:, None, :]
        system[:, k, :k] = system[:, :k, k] = active
        # A pseudoinverse permits duplicates and gives a minimum-norm
        # solution on a singular face. Only the last RHS component is one.
        if iteration <= 2 * k:
            proposal = np.linalg.pinv(system, hermitian=True, rcond=1e-13)[:, :k, k]
        else:
            # Nearly singular faces can lose a descent direction under rank
            # truncation. Stabilize the solve and still check the unmodified
            # objective's optimality gap below.
            system[:, :k, :k] += 1e-12 * np.eye(k)
            rhs = np.zeros((len(rows), k + 1, 1))
            rhs[:, k, 0] = 1
            proposal = np.linalg.solve(system, rhs)[:, :k, 0]
        proposal[~active] = 0
        w = weights[rows]
        step = np.ones_like(w)
        np.divide(w, w - proposal, out=step, where=proposal < -1e-11)
        hit = step.argmin(axis=1)
        alpha = step.min(axis=1)
        blocked = alpha < 1
        w += alpha[:, None] * (proposal - w)
        w[blocked, hit[blocked]] = 0
        free[rows[blocked], hit[blocked]] = False
        w = w.clip(min=0)
        weights[rows] = w = w / w.sum(axis=1, keepdims=True)

        gradient = np.einsum("bij,bj->bi", g, w)
        gap = (w * gradient).sum(axis=1) - gradient.min(axis=1)
        release = ~blocked & (gap > 1e-10)
        free[rows[release], gradient[release].argmin(axis=1)] = True
        rows = rows[blocked | release]
    raise ArithmeticError("Linear pool failed to reach simplex optimality")


def mix_crps(day, forecasts, y, window=84):
    """Score an adaptive mixture of empirical distributions for one site.

    Inputs are sorted integer calendar days [n], finite draws [n,K,M,T] and
    outcomes [n,T]. For each day d and target, minimize total CRPS over
    observed rows in [d-window-1, d-2]. A missing outcome is omitted for that
    target and scored NaN. Empty histories receive uniform weights.

    Returns scores [n,T] and model probabilities [n,K,T]. Each draw of model
    k receives mass w_k/M. No pooled draws are resampled.
    """
    day = np.asarray(day)
    forecasts = np.asarray(forecasts, dtype=float)
    y = np.asarray(y, dtype=float)
    if forecasts.ndim != 4 or min(forecasts.shape[1:]) < 1:
        raise ValueError("Expected forecasts of shape [n,K,M,T] with K,M,T positive")
    n, k, _, t = forecasts.shape
    if day.shape != (n,) or not np.issubdtype(day.dtype, np.integer) or (day[1:] < day[:-1]).any():
        raise ValueError("Expected sorted integer calendar days")
    if y.shape != (n, t) or not np.isfinite(forecasts).all():
        raise ValueError("Expected finite draws and outcomes of shape [n,T]")
    if not isinstance(window, (int, np.integer)) or window < 0:
        raise ValueError("Expected a nonnegative integer window")

    day = day.astype(np.int64)
    left = day.searchsorted(day - int(window) - 1)
    right = day.searchsorted(day - 1)
    observed = np.isfinite(y)
    errors = forecasts.transpose(0, 3, 1, 2) - y[:, :, None, None]
    errors[~observed] = 0
    gram = _gram(errors)
    prefix = np.zeros((n + 1, t, k, k))
    np.cumsum(gram, axis=0, out=prefix[1:])
    past = prefix[right] - prefix[left]
    weights = _simplex(past.reshape(n * t, k, k)).reshape(n, t, k)
    scores = np.einsum("nti,ntij,ntj->nt", weights, gram, weights)
    scores[~observed] = np.nan
    return scores, weights.swapaxes(1, 2)

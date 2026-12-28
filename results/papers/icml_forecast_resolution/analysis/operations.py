"""Common forecast revisions. Axes are origin, member, time."""

from pathlib import Path

import evaluate
import numpy as np
from combine_paths import assign, crps, exact
from intervals import limits, project, relax
from optimality.certificate import pairwise
from scipy.ndimage import gaussian_filter1d
from streams import LEVELS, quantiles

HERE = Path(__file__).resolve().parent
evaluate.OUT = HERE


def at_probability(q, p, levels):
    k = (np.searchsorted(levels, p) - 1).clip(0, len(levels) - 2)
    a = ((p - levels[k]) / (levels[k + 1] - levels[k])).clip(0, 1)
    return (q[..., k] + (q[..., k + 1] - q[..., k]) * a).swapaxes(1, 2)


def revisions(x, q, levels=LEVELS, extras=True):
    n = x.shape[1]
    m = quantiles(q, n, levels)
    lo, hi = limits(q, levels, n)
    rank = assign(x, m)
    alt = assign(x, at_probability(q, np.arange(1, n + 1) / (n + 1), levels))
    col = exact(x, m)
    ans = dict(
        rank=rank,
        ecc=alt,
        column=col,
        interval=relax(x, rank, lo, hi),
        smooth=x + gaussian_filter1d(rank - x, 1.5, axis=-1),
    )
    if extras:
        pairs = pairwise(x, col, lam=4, sweeps=2)
        ans.update(
            pairs=pairs,
            relax=relax(x, pairs, lo, hi),
            project=project(x, lo, hi),
            average=(rank + x) * 0.5,
        )
    return ans


def measure(x, y):
    # The CRPS of the empirical forecast. Endpoint and multi-step changes are additional controls.
    d = evaluate.summary(x, y)

    def endpoint(p):
        return np.abs(p[..., -1:] - p[..., :1])

    d["displacement"] = crps(endpoint(x), endpoint(y))[:, 0]

    def high(p):
        return np.max(np.abs(p[..., 2:] - p[..., :-2]), axis=-1, keepdims=True)

    d["two_step"] = crps(high(x), high(y))[:, 0]
    return d


def results(name, family, paths, y, dates=None):
    if dates is not None:
        paths = {k: p.clip(min=0) for k, p in paths.items()}
    row = dict(
        n=len(y),
        name=name,
        family=family,
        metrics={k: measure(v, y) for k, v in paths.items()},
        diag={k: evaluate.diagnostic(v, y) for k, v in paths.items()},
    )
    if dates is not None:
        row["dates"] = dates
    return row

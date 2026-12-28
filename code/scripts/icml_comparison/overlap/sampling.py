"""Common case selection and uniform random origins on a rolling two-year panel."""

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.append(str(ROOT / "code/scripts/icml_2027"))
from experiments import panel, valid  # noqa: E402

OUT = ROOT / "results/experiments/icml_comparison/overlap"
WINDOW = 672 * 48
H = 64
C = 336
GAP = 15
DOSES = (1, 4)
SEEDS = (103, 239, 379)
BATCH = 256
SOURCES = ("sense", "uci")
SIZES = ("tiny", "mini")
ARMS = ("disjoint", "prefix", "contemporary", "full")
PROBS = np.arange(1, 10) / 10


def save(name, **items):
    tmp = OUT / (name + f".{os.getpid()}.partial.npz")
    np.savez(tmp, **items)
    tmp.replace(OUT / (name + ".npz"))


def read(name):
    with np.load(OUT / (name + ".npz"), allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def prepare(source):
    dates, y, g, active, first = panel(source, final=True)
    if source == "uci":
        # The input loader sorts the historically active customers by a fixed digest.
        g, y = g[:80], y[:, :80]
    start = dates.get_loc(first)
    t, m, h = y.shape
    assert h == 48
    cut = start * h - GAP
    g = np.unique(g, return_inverse=True)[1]
    scale = np.nanmean(y[: start - 1], axis=(0, 2))
    assert (scale > 0).all()
    day, j = np.where(
        np.column_stack([valid(y[:, k], active) for k in range(m)])
        & (np.arange(t) >= start)[:, None]
    )
    assert np.array_equal(np.unique(j), np.arange(m))
    # Exclude clock changes inside train crops too.
    y[~active] = np.nan
    x = y.transpose(1, 0, 2).reshape(m, -1).astype("float32")
    origin = day * 48 - GAP
    assert np.isfinite(y[day, j]).all()
    # Deterministic paired folds. Within each trust, split evenly and allocate
    # the extra series to the smaller fold. No evaluation values enter the split.
    rng = np.random.default_rng(606)
    fold = np.zeros(m, int)
    pos = 0
    for group in rng.permutation(np.unique(g)):
        ids = rng.permutation(np.flatnonzero(g == group))
        fold[ids] = (np.arange(len(ids)) + pos) % 2
        pos += len(ids)
    sib = np.array([np.any((fold != fold[k]) & (g == g[k])) for k in range(m)])
    assert abs(np.sum(fold == 1) - np.sum(fold == 0)) <= 1
    assert cut - WINDOW >= C
    # A shift of forecast endpoints changes the allowed date range, not its length.
    ends = np.array([cut, t * h])
    ok = np.isfinite(x)
    cnt = np.pad(np.cumsum(ok, axis=1, dtype=np.int32), [(0, 0), (1, 0)])
    good = np.zeros_like(ok)
    ix = np.arange(C, t * h - H + 1)
    good[:, ix] = (cnt[:, ix] - cnt[:, ix - C] >= 269) & (cnt[:, ix + H] - cnt[:, ix] == H)
    for endpoint in ends:
        assert good[:, endpoint - WINDOW : endpoint - H + 1].any(1).all()
    print(
        source, dates[start], dates[-1], len(day), m, np.bincount(fold), int(sib.sum()), flush=True
    )
    save(
        source,
        x=x,
        scale=scale,
        day=day,
        j=j,
        g=g,
        origin=origin,
        ends=ends,
        good=good,
        fold=fold,
        sib=sib,
        dow=np.asarray(dates.dayofweek),
        doy=np.asarray(dates.dayofyear),
        active=active,
    )


def blocks(d, f, period, seed):
    """Sample sequences uniformly, then valid half-hour origins with replacement."""
    sites = np.flatnonzero(d["fold"] == f)
    end = d["ends"][period]
    begin = end - WINDOW
    eligible = [np.flatnonzero(d["good"][s, begin : end - H + 1]) + begin for s in sites]
    # Identical uniforms and item ordering across both scales and the two time windows.
    n = round(WINDOW / H * (len(d["fold"]) / 2) / BATCH) * BATCH
    rng = np.random.default_rng([seed, f, 111])
    pools = np.concatenate(eligible)
    sizes = np.array(list(map(len, eligible)))
    offsets = np.cumsum(sizes) - sizes
    for _ in range(max(DOSES)):
        u = rng.integers(len(sites), size=n)
        q = (rng.random(n) * sizes[u]).astype(int)
        at = pools[offsets[u] + q]
        s = sites[u]
        assert at.min() >= begin and at.max() + H <= end
        assert d["good"][s, at].all()
        yield s, at


def empirical(q, y, scale):
    """CRPS of a discrete forecast with masses .15,.10,...,.10,.15."""
    q = np.sort(np.asarray(q, dtype=float), axis=1)
    assert q.shape == (len(y), 9, 48) and np.isfinite(q).all() and np.isfinite(y).all()
    w = np.array([0.15] + [0.1] * 7 + [0.15])[None, :, None]
    return (
        np.sum(w * (np.abs(q - y[:, None]) - q * (2 * np.cumsum(w, 1) - 1 - w)), axis=1).mean(1)
        / scale
    ) * 100


if __name__ == "__main__":
    os.umask(0o077)
    OUT.mkdir(exist_ok=True, parents=True)
    for source in SOURCES:
        prepare(source)

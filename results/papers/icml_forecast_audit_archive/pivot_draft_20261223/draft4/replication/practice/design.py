"""Dates, folds, subsets and training batches for the study in PROTOCOL.md. No GPU needed."""

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "domains")]
from inputs import DEST  # noqa: E402
from sampling import read  # noqa: E402

ROOT = HERE.parent
OUT = DEST / "practice"
SOURCES = ("uci",)  # the SENSE series cannot be shared
BLOCK, NEAR, YEAR = 28, 9, 365  # days per block, smallest distance to a held-out day, candidate days
REPS, FOLDS = 4, 5
CTX, LAG, H = 336, 15, 48  # readings at 16:30, readings until midnight, readings in the target day
END = CTX + LAG  # column of the first target reading
WINDOW = 63  # readings after the origin that count in the loss of a sampled window
SHARES = (1.0, 0.25, 0.0625)
CONTEXTS = (48, 96, 192, END)  # context lengths of the windows with mixed contexts
# Readings still missing at each forecast origin (16:00 to midnight), then shorter contexts at 16:30.
VIEWS = [(k, None) for k in range(16, -1, -1)] + [(15, 48), (15, 96), (15, 192)]


def panel(src):
    """The public series. The archive takes a minute to parse, so the result is kept beside the outputs."""
    path = OUT / f"{src}_series.npz"
    if not path.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        part = OUT / f"{src}_{os.getpid()}.part"
        with part.open("wb") as f:
            np.savez(f, **read(src))
        part.replace(path)
    with np.load(path) as f:
        return dict(f)


def electricity(src):
    """Rows of 399 readings for every eligible day of the fine-tuning year, and their labels."""
    d = panel(src)
    cutoff = (d["ends"][0] + LAG) // 48
    cand = np.arange(cutoff - YEAR, cutoff - 8)
    x, j, day = [], [], []
    for k, series in enumerate(d["x"]):
        w = series[cand[:, None] * 48 + np.arange(-END, H)]
        ok = np.isfinite(w).all(1)
        x.append(w[ok])
        j.append(np.full(ok.sum(), k))
        day.append(cand[ok] - cand[0])
    j = np.concatenate(j)
    return np.concatenate(x), d["scale"][j], j, d["g"][j], np.concatenate(day)


def groups(day, rep):
    """Calendar blocks of 28 days, the same for every series, in five random groups."""
    n = day.max() // BLOCK + 1
    order = np.random.default_rng([881201, rep]).permutation(n)
    g = np.empty(n, int)
    for k, b in enumerate(np.array_split(order, FOLDS)):
        g[b] = k
    return g[day // BLOCK]


def split(day, group, fold):
    """Training and held-out targets. No training window shares a reading with a held-out one."""
    test = group == fold
    held = np.unique(day[test])
    lookup = np.abs(np.arange(day.max() + 1)[:, None] - held).min(1)
    return (lookup[day] >= NEAR) & ~test, test


def rank(j, rep):
    """Random rank of each day within its series, in (0, 1). A share f keeps the days below f."""
    rng = np.random.default_rng([881202, rep])
    u = np.empty(len(j))
    for k in np.unique(j):
        ix = np.flatnonzero(j == k)
        u[ix] = (rng.permutation(len(ix)) + 0.5) / len(ix)
    return u


def order(ids, seed, passes, batch):
    """One permutation of the targets per pass, padded with -1 to whole batches."""
    rng = np.random.default_rng([881203, seed])
    rows = np.stack([rng.permutation(ids) for _ in range(passes)])
    return np.pad(rows, [(0, 0), (0, -len(ids) % batch)], constant_values=-1).reshape(passes, -1, batch)


def stream(ids, seed, steps, batch):
    """The same permutations end to end, cut after a fixed number of updates."""
    rng = np.random.default_rng([881203, seed])
    need = steps * batch
    rows = np.concatenate([rng.permutation(ids) for _ in range(-(-need // len(ids)))])
    return rows[:need].reshape(steps, batch)


def missing(shape, seed, arm):
    """Readings that have not arrived at the training origin of each presentation."""
    if arm.startswith("early"):
        return np.full(shape, LAG)
    if arm == "late":
        return np.zeros(shape, int)
    rng = np.random.default_rng([881204, seed])
    if arm == "random":
        return rng.integers(0, 17, shape)
    if arm.startswith("windows"):  # origins on every half hour of a day, all 63 following readings in the loss
        return rng.integers(LAG, LAG + 48, shape)
    raise ValueError(arm)


def contexts(shape, seed, arm):
    """Longest history given to each presentation, or None for all of it."""
    if arm.endswith("96"):
        return np.full(shape, 96)
    if arm.endswith("mixed"):
        return np.random.default_rng([881205, seed]).choice(CONTEXTS, shape)
    return None


def batches(x, ids, miss, arm, ctx=None):
    """History aligned right in 351 columns and 64 leads, NaN where unavailable or outside the loss."""
    import torch

    t = torch.as_tensor(ids, device=x.device)
    m = torch.as_tensor(miss, device=x.device)[..., None]
    row = x[t.clamp_min(0)]
    dim = row.ndim - 1
    pos = END - m
    col = pos + torch.arange(-END, 0, device=x.device)
    hist = torch.where(col >= 0, row.gather(dim, col.clamp_min(0)), torch.nan)
    if ctx is not None:
        away = torch.arange(END, 0, -1, device=x.device)
        hist = torch.where(away <= torch.as_tensor(ctx, device=x.device)[..., None], hist, torch.nan)
    windows = arm.startswith("windows")
    y = pos + torch.arange(64, device=x.device)
    ok = (t >= 0)[..., None] & ((y < pos + WINDOW) if windows else (y >= END) & (y < END + H))
    lab = torch.where(ok, row.gather(dim, y.clamp_max(END + H - 1)), torch.nan)
    assert torch.equal(lab.isfinite().sum(-1), (t >= 0) * (WINDOW if windows else H))
    return torch.cat([hist, lab], -1)


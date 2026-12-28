# ruff: noqa: UP031
"""Robust check without squared errors: after an upward revision, is the later median too high more often than after a downward one?
Rational use of the new information gives equal shares. e = median - truth."""

import sys

import numpy as np
from load import ANCHORS, OFF, ROOT, get

CHP = np.load(ROOT / "main.npz")["chp"].astype(bool)
nd = len(ANCHORS)
BLK = np.arange(nd) // 14
B = BLK.max() + 1  # noqa: E702
rng = np.random.default_rng(3)
DR = rng.integers(0, B, (999, B))  # noqa: E702


def report(title, ec, ef, blk):
    """ec, ef [case, site, lead]; blk [case]"""
    L = ec.shape[2]
    day = np.arange(L) // 48
    nday = day.max() + 1  # noqa: E702
    up = ef > ec
    dn = ef < ec
    hi = ef > 0
    ok = np.isfinite(ec) & np.isfinite(ef)  # noqa: E702
    T = np.zeros((B, 2, nday, 4))
    for g, sm in enumerate((np.ones(77, bool), ~CHP)):
        for d in range(nday):
            sl = ok[:, sm][:, :, day == d]
            u = up[:, sm][:, :, day == d] & sl
            n = dn[:, sm][:, :, day == d] & sl
            h = hi[:, sm][:, :, day == d]  # noqa: E702
            v = np.stack(
                [(u & h).sum((1, 2)), u.sum((1, 2)), (n & h).sum((1, 2)), n.sum((1, 2))], 1
            ).astype("f8")
            np.add.at(T[:, g, d], blk, v)
    print(
        f"\n## {title}: share of later medians above the truth after an upward | downward revision, difference [95% CI] (points)"
    )
    for g, name in enumerate(("all sites", "without CHP")):
        cells = []
        for d in range(nday):
            t = T[:, g, d]
            tot = t.sum(0)
            bt = t[DR].sum(1)  # noqa: E702
            f = lambda X: 100 * (X[..., 0] / X[..., 1] - X[..., 2] / X[..., 3])  # noqa: E731
            lo, hi_ = np.percentile(f(bt), [2.5, 97.5])
            cells.append(
                "d%d %4.1f|%4.1f  %+5.1f [%+5.1f,%+5.1f]"
                % (d + 1, 100 * tot[0] / tot[1], 100 * tot[2] / tot[3], f(tot), lo, hi_)
            )  # noqa: UP031
        print(f"  {name}: " + ";  ".join(cells))


mode = sys.argv[1]
if mode == "cov":
    for pair in sys.argv[2:]:
        c, f = pair.split(":")
        Ec, Ef = np.asarray(get(c)), np.asarray(get(f))  # noqa: E702
        report(
            f"same issue {c} -> {f}",
            Ec.reshape(-1, 77, 336),
            Ef.reshape(-1, 77, 336),
            np.repeat(BLK, 4),
        )
else:
    step = int(sys.argv[2])
    org = (ANCHORS[:, None] + np.array(OFF)[None, :]).ravel()  # noqa: E702
    for key in sys.argv[3:]:
        E = np.asarray(get(key)).reshape(-1, 77, 336)
        s = np.flatnonzero(org[step:] - org[:-step] == 12 * step)
        L = 336 - 12 * step  # noqa: E702
        report(
            f"update after {6 * step} h, {key}",
            E[s][:, :, 12 * step :][:, :, :288],
            E[s + step][:, :, :L][:, :, :288],
            BLK[(s + step) // 4],
        )

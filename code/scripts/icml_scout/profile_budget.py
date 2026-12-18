"""Finite-panel CRPS with random subsamples of units and shared dates.

Average exactly over all subpanels. No resampling error in the reported means.
The task varies the number of complete earlier event outcomes available.
"""

import argparse
import time
from itertools import combinations, permutations, product

import numpy as np
from profile_events import DEST, SOURCES, dataset, summary
from scipy.spatial.distance import cdist


def distances(panel):
    # panel is (2, m, D, 48). Return mean |y - y'| separately by cell relation.
    _, m, D, s = panel.shape
    f = panel.reshape(-1, s)
    r = cdist(f, f, metric="cityblock").reshape(2, m, D, 2, m, D) / s

    def within(a):
        u = (np.einsum("ijik->", a)) / (m * D * (D - 1))
        v = (np.einsum("ijkj->", a)) / (m * (m - 1) * D)
        z = (a.sum() - u * m * D * (D - 1) - v * D * m * (m - 1)) / (m * D * (m - 1) * (D - 1))
        return u, v, z

    u, v, z = np.array([within(r[k, :, :, k]) for k in range(2)]).T
    c = r[0, :, :, 1]
    same = np.einsum("ijkj->", c) / (m * m * D)
    apart = (c.sum() - same * m * m * D) / (m * m * D * (D - 1))
    return u, v, z, same, apart


def expected(stats, rows, cols):
    u, v, z, same, apart = stats
    within = ((cols - 1) * u + (rows - 1) * v + (rows - 1) * (cols - 1) * z) / (rows * cols)
    cross = (same + (cols - 1) * apart) / cols
    return within, cross


def scattered(stats, m, D, k):
    """Expected within-sample distance for k different cells of a fixed profile."""
    assert 2 <= k <= m and D >= 2
    u, v, z, _, _ = stats
    p = (D - 1) / (m * D - 1)
    q = (m - 1) / (m * D - 1)
    uniform = p * u + q * v + (1 - p - q) * z
    count = np.bincount(np.arange(k) % D)
    same = count @ (count - 1) / (k * (k - 1))
    balanced = same * v + (1 - same) * z
    return (1 - 1 / k) * np.array([uniform, balanced])


def verify():
    from profile_events import score

    rng = np.random.default_rng(855)
    p = rng.random((2, 4, 3, 4))
    t = rng.random(4)
    a = np.abs(p - t).mean((1, 2, 3))
    for m, D in product([1, 2, 4], [1, 2, 3]):
        within, cross = expected(distances(p), m, D)
        pool = a.mean() - 0.25 * (within.mean() + cross)
        idx = list(combinations(range(4), m))
        actual = []
        for i, j, z in product(idx, idx, combinations(range(3), D)):
            q = np.stack([p[0, list(i)][:, list(z)], p[1, list(j)][:, list(z)]])
            actual.append([score(q[0].reshape(-1, 4), t), score(q.reshape(-1, 4), t)])
        np.testing.assert_allclose(
            np.mean(actual, axis=0), 100 * np.array([a[0] - 0.5 * within[0], pool]), atol=1e-10
        )
    for k in (2, 3, 4):
        coeff = scattered(distances(p), 4, 3, k)
        uniform = [score(p[0].reshape(-1, 4)[list(j)], t) for j in combinations(range(12), k)]
        balanced = [
            score(p[0, list(i), np.resize(j, k)], t)
            for i, j in product(permutations(range(4), k), permutations(range(3)))
        ]
        np.testing.assert_allclose(
            [np.mean(uniform), np.mean(balanced)], 100 * (a[0] - 0.5 * coeff[:, 0]), atol=1e-10
        )


def panel_risk(d, mode):
    ids = np.flatnonzero(d["test"])
    seq = np.random.default_rng(121).permutation(d["j"].max() + 1)
    loss = []
    panels = []
    for day in np.unique(d["i"][ids]):
        earlier = np.unique(d["i"][d["i"] < day])[-8:]
        D = len(earlier)
        assert D >= 2
        # The same eligible units and profiles define every historical budget.
        pos = np.full((len(seq), D), -1)
        for r, date in enumerate(earlier):
            js = np.flatnonzero(d["i"] == date)
            pos[d["j"][js], r] = js
        pts = pos[seq]
        pts = pts[(pts >= 0).all(1)]
        cache = {}
        for q in np.flatnonzero(d["i"] == day):
            g = d["g"][q]
            pairs = pts[d["g"][pts[:, 0]] != g][:32]
            m = len(pairs) // 2
            assert m >= 8
            pairs = pairs[: 2 * m]
            key = tuple(pairs[:, 0])
            if key not in cache:
                x = d["contrast"][pairs].mean(1)
                z = pairs[x.argsort(kind="stable")].reshape(2, m, D)
                values = d["y"][z]
                if mode == "off":
                    values = values - d["off"][z]
                stats = distances(values)
                cache[key] = (np.median(x), values, stats)
            cut, panel, stats = cache[key]
            h = int(d["contrast"][q] > cut)
            # For the reference-corrected score the full predictive distribution
            # is translated, with no clipping to preserve pairwise distances.
            obs = d["y"][q] - (d["off"][q] if mode == "off" else 0)
            a = np.abs(panel - obs).mean((1, 2, 3))
            out = {}
            for label, rows, cols in [
                ("one", 1, 1),
                ("same_date", 8, 1),
                ("two_dates", 4, 2),
                ("many_dates", 8 // min(D, 4), min(D, 4)),
                ("all", m, D),
            ]:
                # The first Seattle dates have D=2,3. Use a power of two for equal cost.
                if label == "many_dates" and cols < 4:
                    rows, cols = 4, 2
                within, cross = expected(stats, rows, cols)
                out["pool_" + label] = a.mean() - 0.25 * (within.mean() + cross)
                out["match_" + label] = a[h] - 0.5 * within[h]
            for design, dist in zip(
                ("uniform", "balanced"), scattered(stats, m, D, 8), strict=True
            ):
                out["match_" + design] = a[h] - 0.5 * dist[h]
            # Squared Hilbert contrast, with independent units and dates in the estimate of B.
            B = (stats[4] - stats[2].mean()) / 4
            A = (cross - within.mean()) / 4
            assert A >= -1e-8
            weight = float(np.clip(B / A, 0, 1)) if A > 1e-10 else 0.0
            for k, w in (("contract", weight), ("equal", 0.5)):
                out[k] = (1 - w) * out["pool_all"] + w * out["match_all"] - w * (1 - w) * A
            panels.append([m, D, B, A, weight])
            loss.append(out)
    scores = {name: 100 * np.array([row[name] for row in loss]) for name in loss[0]}
    result = summary(d, ids, scores)
    meta = np.array(panels)
    for k, name in enumerate(
        ["units_each", "dates_available", "disjoint_signal", "empirical_contrast", "weight"]
    ):
        result[name] = np.mean(meta[:, k])
    return result


if __name__ == "__main__":
    verify()
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=SOURCES, nargs="+", default=SOURCES)
    p.add_argument("--raw", action="store_true")
    args = p.parse_args()
    t0 = time.monotonic()
    for src in args.source:
        d = dataset(src, args.raw)
        for mode in ["level", "off"]:
            tab = panel_risk(d, mode)
            print(src, mode, round(time.monotonic() - t0, 1), flush=True)
            print(tab[tab.reference.eq("pool_all")].round(4).to_string(index=False), flush=True)
            tab.to_csv(DEST / (src + "_budget_" + mode + ".csv"), index=False)

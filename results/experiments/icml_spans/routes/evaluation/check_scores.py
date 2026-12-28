"""Small independent checks. No external data or forecasts needed."""

import itertools as it
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate import COLS, calc
from scipy.spatial.distance import cdist
from scipy.special import rel_entr

HERE = Path(__file__).parent


def labels(x, h, levels):
    """Integrate labels by enumerating consecutive midpoints per band."""
    t = len(x)
    a = np.zeros((len(levels) - 1, t * h + 1))
    offsets = x.max() - x
    for b, (lo, hi) in enumerate(zip(levels[:-1], levels[1:], strict=True)):
        grid = np.unique(np.clip(np.r_[lo, offsets, hi], lo, hi))
        for left, r in zip(grid[:-1], grid[1:], strict=True):
            ij = np.flatnonzero(offsets <= (r + left) / 2)
            width = ij[-1] - ij[0]
            idx = ij[0] + width * t if width < h else -1
            a[b, idx] += (r - left) / (hi - lo)
    return a


def gaps(x, h):
    t = x.shape[1]
    windows = [(j, k) for k in range(1, h + 1) for j in range(t - k + 1)]
    # For each window compute the actual highest remaining reading outside it.
    g = np.array([x.max(1) - np.column_stack([x[:, :j], x[:, j + k :]]).max(1) for j, k in windows])
    return np.array([k for j, k in windows]), g.T


def increments(x):
    j, k = np.triu_indices(x.shape[1], 1)
    return np.sqrt(np.abs(x[:, j] - x[:, k])), 1 / (k - j)


def independent(x):
    t = x.shape[1]
    h = t // 4
    edges = np.arange(5) * 0.05
    out = {}
    dist = cdist(x, x) / np.sqrt(t)
    out["energy"] = dist[:-1, -1].mean() - 0.5 * dist[:-1, :-1].mean()
    z, w = increments(x)
    out["variogram"] = np.average((z[:-1].mean(0) - z[-1]) ** 2, weights=w)
    lab = np.array([labels(row, h, edges) for row in x])
    p = lab[:-1].mean(0)
    y = lab[-1]
    out["span_brier"] = 1 + ((p * p - 2 * p * y).sum(1)).mean()
    out["uncovered_mass"] = y[p == 0].sum() / 4
    out["zero_support"] = float(out["uncovered_mass"] > 0)
    lengths, g = gaps(x, h)
    for f in ("001", "01", "05"):
        eps = float("0." + f)
        out["log_" + f] = -(y * np.log((1 - eps) * p + eps / (len(lengths) + 1))).sum() / 4
    values = np.minimum(g[:, :, None], edges)
    band = np.diff(values, axis=2) / 0.05
    q = band[:-1].mean(0)
    bs = (q * q - 2 * q * band[-1] + band[-1]).sum(1) * 5
    out["gap_all"] = bs.mean()
    out["gap_four"] = bs[lengths == t // 6].mean()
    r = 100 * values[-1, :, 1:]
    v = 100 * values[:-1, :, 1:].mean(0)
    out["value_mse"] = np.mean(((v - r) / (edges[1:] * 100)) ** 2)
    a = []
    for dur, b in it.product([t // 12, t // 6, h], [0, 1, 3]):
        mask = lengths == dur
        best = mask & (v[:, b] >= v[mask, b].max() - 1e-10)
        a.append(r[best, b].mean() / edges[b + 1])
    out["nine"] = np.mean(a)
    both = np.column_stack([lengths == t // 12, lengths == t // 6])
    utility = v[:, [3, 1]][both]
    best = utility.max()
    got = r[:, [3, 1]][both][utility >= best - 1e-10].mean()
    out["joint"] = (got * best - 0.5 * best**2) / 20
    return out


def parity_proof():
    rows = []
    bits = np.array(list(it.product((0, 1), repeat=3)))
    i, j, k = bits.T
    paths = np.c_[90 + 9 * i, 90 + 9 * j, np.full(8, 100), 90 + 9 * (1 - j), 90 + 9 * k]
    for background in (False, True):
        # The two extra readings never limit the reduction. Half are equal
        # and half may be interchanged, preserving both univariate distributions.
        if background:
            paths = np.vstack(
                [
                    np.column_stack([paths, np.tile(pair, (8, 1))])
                    for pair in [(0, 0), (60, 60), (0, 60), (60, 0)]
                ]
            )

        def law(a, nuisance, background=background):
            w = np.where(bits.sum(1) % 2 == 0, a, 1 - a) / 4
            if not background:
                return w
            return np.kron([nuisance / 2] * 2 + [(1 - nuisance) / 2] * 2, w)

        t = paths.shape[1]
        truth = law(0.6, 0.9)
        prob = np.stack([labels(p, 2, [0, 10])[0] for p in paths])
        lens, g = gaps(paths, 2)
        r = np.minimum(10, g)
        actual = truth @ r
        inc, w = increments(paths)
        dist = cdist(paths, paths) / np.sqrt(t)
        for a, b in (
            [(0.6, 0.9), (0.49, 0.9), (0.6, 0.1)]
            if background
            else [(0.6, 0.9), (0.49, 0.9), (0.99, 0.9)]
        ):
            q = law(a, b)
            for s in range(t):
                for z in np.unique(paths[:, s]):
                    test = paths[:, s] == z
                    np.testing.assert_allclose(q @ test, truth @ test)
            if not background:
                for s, u in it.combinations(range(t), 2):
                    for z in np.unique(paths[:, [s, u]], axis=0):
                        test = (paths[:, [s, u]] == z).all(axis=1)
                        np.testing.assert_allclose(q @ test, truth @ test)
            predicted = q @ r
            best = np.argmax(np.where(lens == 2, predicted, -np.inf))
            gain = actual[best]
            err = q - truth
            row = dict(
                example="irrelevant dependence" if background else "changing costs",
                even_probability=a,
                low_readings_equal=b if background else np.nan,
                span_log_excess=rel_entr(truth @ prob, q @ prob).sum(),
                span_brier_excess=np.sum((err @ prob) ** 2),
                grid_gap_excess=np.mean((err @ r) ** 2) / 10,
                energy_excess=-0.5 * err @ dist @ err,
                variogram_excess=np.average((err @ inc) ** 2, weights=w),
                start=best - t + 1,
                predicted_reduction=predicted[best],
                realised_expectation=gain,
                net_at_cost_3=(gain - 3 if predicted[best] > 3 else 0),
            )
            rows.append(row)
    table = pd.DataFrame(rows)
    for score in ["span_log_excess", "span_brier_excess", "grid_gap_excess"]:
        assert 0 < table[score][1] < table[score][2]
        assert table[score][4] > table[score][5] - 1e-14 and abs(table[score][5]) < 1e-14
    np.testing.assert_allclose(table.variogram_excess[:3], 0, atol=1e-14)
    np.testing.assert_allclose(table.realised_expectation, [2.35, 1.9, 2.35, 2.35, 1.9, 2.35])
    np.testing.assert_allclose(table.net_at_cost_3, [0, 0, -0.65, 0, 0, 0])
    for score in ["energy_excess", "variogram_excess"]:
        assert table[score][4] + 1e-8 < table[score][5]
    print(table.round(7).to_string(index=False))
    table.to_csv(HERE / "tables/counterexamples.csv", index=False)


def regret_range():
    rng = np.random.default_rng(42)
    for _ in range(1000):
        v, q = rng.uniform(size=(2, 10))
        if _ % 3 == 0:
            v = np.maximum(q, v)
        if _ % 3 == 1:
            q = np.maximum(q, v)
        v = np.r_[0, v]
        q = np.r_[0, q]
        e = v - q
        j = e.argmin()
        # At baseline price q every option ties. Favour the minimum
        # error action or prefer the outside option by an arbitrarily small fee.
        c = q.copy()
        if j:
            c[j] -= min(1e-9, q[j] / 2)
        else:
            c[1:] += 1e-9
        regret = (v - c).max() - (v - c)[(q - c).argmax()]
        assert c.min() >= 0 and 0 <= np.ptp(e) - regret + 1e-12 < 2e-9


if __name__ == "__main__":
    parity_proof()
    regret_range()
    rng = np.random.default_rng(34)
    for t in (24, 48, 96, 288):
        x = rng.random((6, t))
        for a in [x, np.round(x * 8) / 8, np.ones_like(x)]:
            check = independent(a)
            out = calc(a[None, :-1, :], a[None, -1, :])
            for key in COLS:
                np.testing.assert_allclose(out[key][0], check[key], atol=1e-10, rtol=0, err_msg=key)
    print("All checks passed")

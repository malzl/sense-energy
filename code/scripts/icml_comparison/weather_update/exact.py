"""Exact reuse contrast for empirical error distributions, averaged over size-n subsets."""

import numpy as np
import pandas as pd
from cases import PAPER
from verify import archive

SIZES = np.array([4, 8, 12, 16, 20, 24])


def crps(samples, outcome):
    a = np.sort(samples, axis=-1)
    n = a.shape[-1]
    weight = (2 * np.arange(n) + 1 - n) / n
    return (np.abs(a - outcome[..., None]) - weight * a).mean(-1)


def check(z):
    # Circular subsets of a permutation give every other date equal weight.
    rng = np.random.default_rng(2160)
    m = len(z)
    i = 0
    rest = rng.permutation(np.arange(1, m))
    ix = rest[(np.arange(m - 1)[:, None] + np.arange(m - 1)) % (m - 1)]
    direct = []
    for arm in (0, 1):
        for n in SIZES:
            hold = ix[:, :n]
            seen = hold.copy()
            seen[:, 0] = i

            def benefit(sub, arm=arm):
                samples = z[sub, arm].transpose(0, 2, 1)
                return (crps(samples, z[i, 0]) - crps(samples, z[i, 1])).mean()

            v, b = benefit(hold), benefit(seen)
            a = np.abs(z[i, 0] - z[i, 1]).mean()
            np.testing.assert_allclose(b, (1 - 1 / n) * v + (2 * arm - 1) * a / n, atol=1.0e-10)
            direct.append((v, b))
    return direct


def records(x, required):
    ii = []
    jj = []
    a = []
    early = []
    late = []
    for site in range(x.shape[1]):
        ix = np.flatnonzero(np.isfinite(x[:, site]).all((1, 2)))
        if len(ix) < required:
            continue
        z = x[ix, site]
        m = len(ix)
        if required == 25:
            check(z)
        revision = np.abs(z[:, 0] - z[:, 1]).mean(1)
        for k, output in enumerate((early, late)):
            d = (
                np.abs(z[:, None, 0] - z[None, :, k]) - np.abs(z[:, None, 1] - z[None, :, k])
            ).mean(2)
            np.testing.assert_allclose(np.diag(d), (2 * k - 1) * revision, atol=1.0e-10)
            assert np.all(np.abs(d) <= revision[:, None] + 1.0e-9)
            # Directly score every equal-size alternative calibration subset via inclusion probabilities.
            np.fill_diagonal(d, 0.0)
            output.append((ix, d))
        ii.extend(ix)
        jj.extend([site] * m)
        a.extend(revision)
    return np.array(ii), np.array(jj), np.array(a), early, late


def estimate(x, days, required):
    i, j, a, e, late = records(x, required)
    print("minimum", required, "cases", len(i), "stations", len(set(j)), flush=True)
    b = (days - days.min()) // 14
    rng = np.random.default_rng(744103)
    u = np.vstack((np.ones((1, 64)), rng.exponential(size=(3999, 64))))
    p = np.vstack((np.ones((1, b.max() + 1)), rng.exponential(size=(3999, b.max() + 1))))
    w = u[:, j] * p[:, b[i]]
    w /= w.sum(1, keepdims=True)
    avg = w @ a
    rows = []
    for arm, parts in enumerate([e, late]):
        v = np.zeros(len(w))
        start = 0
        for ix, mat in parts:
            m = len(ix)
            weights = p[:, b[ix]]
            z = (weights @ mat.T) / (weights.sum(1, keepdims=True) - weights)
            v += np.einsum("ij,ij->i", w[:, start : start + m], z)
            start += m
        assert start == len(i)
        np.testing.assert_allclose(
            v[0], np.sum([mat.sum() / (len(ix) - 1) for ix, mat in parts]) / len(i)
        )
        for n in SIZES[required > SIZES]:
            apparent = (1 - 1 / n) * v + (2 * arm - 1) * avg / n
            gap = v - apparent
            assert np.all(gap * (1 - 2 * arm) >= -1.0e-10)
            for label, data in dict(
                revision=avg, held=v, included=apparent, difference=gap
            ).items():
                rows.append(
                    [
                        required,
                        len(set(j)),
                        len(i),
                        "early" if arm == 0 else "late",
                        n,
                        label,
                        data[0],
                        *np.percentile(data[1:], [2.5, 97.5]),
                    ]
                )
    return rows


if __name__ == "__main__":
    _, days, err, _, _, _ = archive()
    rows = []
    for minimum in [25, 17, 9]:
        rows.extend(estimate(err[0][:30], days[:30], minimum))
    frame = pd.DataFrame(
        rows,
        columns=["minimum", "stations", "cases", "correction", "n", "metric", "value", "lo", "hi"],
    )
    frame.to_csv(PAPER / "empirical.csv", index=False)
    print(
        frame.query("minimum==25")
        .pivot(index=["correction", "n"], columns="metric", values="value")
        .round(4)
    )

"""Reproduce the controls and comparisons from aggregate public files."""

import numpy as np
import pandas as pd
from controls import HERE, LEVELS, at, dual, generate, offdiag, quantiles, regularise


def numerical():
    rng = np.random.default_rng(16)
    for n, t in ((5, 3), (6, 15), (16, 28), (28, 48), (32, 13), (64, 96)):
        x = rng.normal(size=(4, n, t))
        q = np.sort(rng.normal(size=(4, t, len(LEVELS))), axis=-1)
        p = (np.arange(n)[None, :, None] + 0.5) / n
        np.testing.assert_allclose(at(q, LEVELS, p), quantiles(q, n, LEVELS))
        y = rng.normal(size=(4, t))
        naive = np.abs(x - y[:, None]).mean(axis=1) - np.abs(x[:, :, None] - x[:, None]).sum(
            axis=(1, 2)
        ) / (2 * n * (n - 1))
        np.testing.assert_allclose(offdiag(x, y), naive, atol=1.0e-12)
        a = rng.normal(size=x.shape)
        corr = np.stack([np.corrcoef(v.T) for v in x])
        vals, U = np.linalg.eigh(corr)
        roots = (U * np.sqrt(vals.clip(min=0))[:, None]) @ U.transpose(0, 2, 1)
        np.testing.assert_allclose(dual(a, x), a @ roots, atol=2.0e-7)
        D = np.diff(np.eye(t), axis=0)
        np.testing.assert_allclose(
            regularise(a), a @ np.linalg.inv(np.eye(t) + 4 * D.T @ D), atol=1.0e-10
        )
        values, _, _ = generate(x, q, LEVELS, rng)
        for k, r in values.items():
            assert np.isfinite(r).all() and r.shape == x.shape
        # Interpolation over the original k/(m+1) grid is a distinct ECC baseline.
        perc = (np.arange(n) + 1.0) / (n + 1)
        for j in range(4):
            for i in range(t):
                np.testing.assert_allclose(
                    np.sort(values["ecc_q"][j, :, i]), np.interp(perc, LEVELS, q[j, i]), atol=1e-10
                )
    print("Interpolation, correlation roots, tridiagonal solver and alternate CRPS verified")


def public(tag):
    raw = pd.read_csv(HERE / (tag + "_raw.csv"))
    stats = pd.read_csv(HERE / (tag + "_scores.csv"))
    meta = raw.drop_duplicates("task")
    assert len(meta) == 31 and meta.family.nunique() == 17 and meta.cases.sum() == 1984
    ids = pd.factorize(meta.family)[0]
    w = np.random.default_rng(71921).exponential(size=(2999, max(ids) + 1))[:, ids]
    w /= w.sum(axis=1, keepdims=True)
    for metric, g in stats.groupby("metric"):
        mat = raw.pivot(index="task", columns="method", values=metric).loc[meta.task]
        scores = np.log(mat.to_numpy().clip(min=1e-12))
        b = w @ scores
        cols = mat.columns
        left = cols.get_indexer(g.method)
        right = cols.get_indexer(g.ref)
        mean = 100 * (1 - np.exp((scores[:, left] - scores[:, right]).mean(0)))
        lo, hi = np.percentile(100 * (1 - np.exp(b[:, left] - b[:, right])), [2.5, 97.5], axis=0)
        np.testing.assert_allclose(
            g[["gain", "low", "high"]].to_numpy(),
            np.stack([mean, lo, hi], axis=1),
            rtol=1e-7,
            atol=2e-6,
        )
    return len(stats)


def reported():
    total = 0
    paths = list(HERE.glob("*_scores.csv"))
    assert len(paths) == 12
    for p in paths:
        tag = p.name[:-11]
        df = pd.read_csv(p)
        if "ctrl" in tag:
            violation = pd.read_csv(HERE / (tag + "_violations.csv")).set_index("method")
            assert (
                (violation.filter(regex="(_project|^project|^relax|^ecc_q)$", axis=0) == 0)
                .all()
                .all()
            )
        assert not df.duplicated(["metric", "method", "ref"]).any()
        assert set(df.metric) == {
            "increment",
            "ramp",
            "step",
            "average",
            "peak",
            "variation",
            "displacement",
            "two_step",
            "offdiag_step",
            "offdiag_ramp",
        }
        ref = pd.read_csv(
            HERE.parent
            / (tag.replace("ctrl", "intervals").replace("spline", "intervals") + "_scores.csv")
        )
        both = df.merge(ref, on=["method", "ref", "metric"], suffixes=("_new", "_old"))
        assert len(both) >= 24
        for key in ["low", "high", "gain"]:
            np.testing.assert_allclose(both[key + "_new"], both[key + "_old"], atol=2e-6)
        if tag.startswith("public"):
            total += public(tag)
        else:
            assert (df.units == 77).all() and (df.cases == 1540).all() and (df.groups == 18).all()
    print(total, "public contrasts reproduced, SENSE controls match the prior study")


def spline_check():
    from scipy.interpolate import make_smoothing_spline
    from splines import cubic, modify

    rng = np.random.default_rng(591)
    for t in (5, 8, 24, 48, 96):
        x = rng.normal(size=(1, 3, t))
        y = np.sort(x, axis=1) * 0.5 + 3
        np.testing.assert_allclose(modify(x, y), x * 0.5 + 3, atol=1.0e-10)
        d, B = cubic(t)
        for lam in (1.0e-3, 0.1, 10.0, 1000.0):
            res = (x @ B / (1 + lam * d)) @ B.T
            ref = make_smoothing_spline(np.arange(t), x[0, 0], lam=lam)(np.arange(t))
            np.testing.assert_allclose(res[0, 0], ref, atol=2.0e-8)
    print("Local linear splines, natural cubic splines verified")


if __name__ == "__main__":
    numerical()
    spline_check()
    reported()

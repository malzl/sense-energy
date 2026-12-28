"""Sensitivity with both the features and the regression outputs indexed from issue time."""

import numpy as np
import pandas as pd
import pilot
from pilot import OUT, RIDGE, SLOTS, K
from scipy.linalg import cho_factor, cho_solve


def fit(data, a, test=None, verify=False):
    x, y, s, scale = data
    assigned = x[np.arange(len(y)), a]
    gap = 15 - SLOTS
    fitted = np.full((len(y), K, 48), np.nan)
    omitted = np.full_like(fitted, np.nan)
    if test is not None:
        xx, yt, st, sct = test
        future = np.full((len(yt), K, 48), np.nan)
    edges = np.unique(np.r_[gap, gap + 48])
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        train = (lo >= gap[a]) & (hi <= gap[a] + 48)
        row = np.flatnonzero(train)
        yy = y[row[:, None], np.arange(lo, hi)[None, :] - gap[a[row], None]]
        f = assigned[train]
        gram = f.T @ f + RIDGE * np.eye(x.shape[-1])
        chol = cho_factor(gram)
        w = cho_solve(chol, f.T @ yy)
        infl = cho_solve(chol, f.T).T
        lev = np.sum(infl * f, axis=1)
        res = (f @ w - yy) / (1 - lev[:, None])
        for b in np.flatnonzero((lo >= gap) & (hi <= gap + 48)):
            span = slice(lo - gap[b], hi - gap[b])
            err = x[:, b] @ w - y[:, span]
            deleted = err.copy()
            deleted[row] += res * (x[row, b] * infl).sum(1)[:, None]
            if verify:
                keep = np.arange(len(row)) != 9
                g = f[keep]
                rebuild = cho_solve(
                    cho_factor(g.T @ g + RIDGE * np.eye(x.shape[-1])), g.T @ yy[keep]
                )
                i = row[9]
                np.testing.assert_allclose(x[i, b] @ rebuild - y[i, span], deleted[i], atol=1e-8)
            fitted[:, b, span] = err
            omitted[:, b, span] = deleted
            if test is not None:
                future[:, b, span] = xx[:, b] @ w - yt[:, span]
    assert np.all(np.isfinite(fitted)) and np.all(np.isfinite(omitted))
    result = np.stack(
        [np.stack([pilot.loss(E[:, b], s, scale) for E in [fitted, omitted]], 1) for b in range(K)],
        1,
    )
    later_scores = (
        np.array([pilot.loss(future[:, b], st, sct).mean() for b in range(K)])
        if test is not None
        else []
    )
    return result, later_scores


if __name__ == "__main__":
    pilot.fit = fit
    cells = []
    summary = []
    for src in ["sense", "uci"]:
        c, d = pilot.evaluate(src, "issue", runs=24, later_runs=4)
        c["alignment"] = "rolling"
        d["alignment"] = "rolling"
        cells.append(c)
        summary.append(d)
        print(
            c.query("mix=='balanced'").groupby(["assigned", "evaluated"]).advantage.mean().unstack()
        )
        print(
            d.groupby(["mix", "evaluated"])[["predicted", "reused", "omitted", "later"]].mean(),
            flush=True,
        )
        pd.concat(cells).to_csv(OUT / "rolling_matrix.csv", index=False)
        pd.concat(summary).to_csv(OUT / "rolling_pilot.csv", index=False)

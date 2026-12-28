"""Direct crossing forecast from available prefixes. No path optimisation."""

import numpy as np
import pandas as pd
from baselines_full import chunks
from evaluate import SCORES, meta
from panel import CACHE, RESULT, sources
from scipy.optimize import isotonic_regression


def prefix(q, a, m, tau, y, levels, al):
    # F(T<=k)=P(max(X1,...,Xk)>tau). Compare the same 32 midpoint quantiles.
    h = m.shape[1]
    n = m.sum(1)
    ix = np.flatnonzero((m == (np.arange(h) < n[:, None])).all(1))
    ix = ix[n[ix].argsort()]
    k = np.r_[1, n[ix]]
    assert k[-1] == h and (np.diff(k) > 0).all()

    def ccdf(x, p):
        u = (np.arange(32) + 0.5) / 32
        loc = np.interp(u, p, np.arange(len(p)))
        r = loc.astype(int)
        v = np.sort(x, axis=-1)
        z = v[..., r] + (loc - r) * (v[..., np.ceil(loc).astype(int)] - v[..., r])
        return (z > tau[:, None, None]).mean(-1)

    g = np.concatenate([ccdf(q[:, :1], levels), ccdf(a[:, ix, 1], al)], 1)
    f = np.array([np.interp(np.arange(1, h + 1), k, isotonic_regression(r).x) for r in g])
    assert (np.diff(f, axis=1) >= -1e-10).all()
    t = np.maximum.accumulate(y, axis=1) > tau[:, None]
    return np.square(f - t).sum(1)


def run(src):
    full = src == "sense_full"
    with np.load(RESULT / "base" / (src + ".npz")) as f:
        ids, q, tau, y, levels, al, w = [
            f[k] for k in ("ids", "q", "tau", "y", "levels", "agg_levels", "window")
        ]
        if not full:
            score = prefix(q, f["agg"], f["masks"], tau, y, levels, al)
    if full:
        keep = ~pd.read_csv(CACHE / "masks.csv").kind.str.startswith("held").to_numpy()
        m = np.load(CACHE / "masks.npy")[keep]
        score = np.zeros(len(q))
        for path, sel, ix in chunks(ids):
            with np.load(path) as f:
                score[sel] = prefix(q[sel], f["agg"][ix][:, keep], m, tau[sel], y[sel], levels, al)
    assert np.isfinite(score).all()
    out = pd.DataFrame(dict(window=w, passage=score))
    if src.startswith("sense"):
        out = pd.concat([meta(src)[0], out], axis=1)
    folder = SCORES / src / "base"
    folder.mkdir(exist_ok=True, parents=True)
    out.to_parquet(folder / "prefix.parquet", index=False)


if __name__ == "__main__":
    for key in sources() + ["sense_full"]:
        if (RESULT / "base" / (key + ".npz")).exists():
            run(key)

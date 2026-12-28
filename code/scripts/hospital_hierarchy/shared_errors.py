"""Which hospitals miss in the same direction at the same time?

Correlation of the forecast errors of pairs of sites in the test period, from the normal scores of the measured demand in the
direct forecasts (so that sites with wide and with narrow forecasts count alike). Two parts: "level", the mean score of a lead
day, and "shape", the deviations of the half-hours from it. Pairs: same trust, same region, same clinical group, other; and by
distance for pairs of different trusts. 95% intervals: exponential weights on fortnights of issues.

    python shared_errors.py [MODEL_INPUTS ...]      writes HOME/hierarchy/shared_errors.csv and shared_distance.csv
"""

import sys

import numpy as np
import pandas as pd
from nodes import HOME, RAM, hierarchy
from reconcile import Forecasts, eligible, place, truth
from scipy.special import ndtri

STORE, OUT = RAM / "normal_scores", HOME / "hierarchy"
BINS = [0, 25, 75, 150, 250, 700]


def scores(h, name):
    """Normal scores [issue, site, half-hour] of the measured demand in the direct forecast."""
    f = STORE / f"{name}.npy"
    if f.exists():
        return np.load(f)
    STORE.mkdir(exist_ok=True, mode=0o700)
    ok, get, b = eligible(h), Forecasts(h, *name.split("_")), h["base"]["anchors"]
    if not all(get.ready(int(k)) for k in b):
        return None
    j, out = h["levels"]["site"], []
    for k in b:
        p, q = get(int(k))
        out.append(ndtri(np.clip(place(p, q[j], truth(h, ok, int(k))[j]), 0.002, 0.998)))
    np.save(f, np.stack(out).astype("f"))
    return np.stack(out).astype("f")


def pairs(h):
    a, u = h["base"], h["sites"]
    i, j = np.triu_indices(len(u), 1)
    la, lo = np.radians(a["coords"][u]).T
    s = (
        np.sin((la[i] - la[j]) / 2) ** 2
        + np.cos(la[i]) * np.cos(la[j]) * np.sin((lo[i] - lo[j]) / 2) ** 2
    )
    same = {k: a[k][u][i] == a[k][u][j] for k in ("trust", "region", "service")}
    t = same["trust"]
    kinds = {
        "same trust": t,
        "same region, other trust": ~t & same["region"],
        "same clinical group, other region": ~t & ~same["region"] & same["service"],
        "other": ~t & ~same["region"] & ~same["service"],
    }
    return i, j, 12742 * np.arcsin(np.sqrt(s)), kinds


def correlation(z, w):
    """Correlation of every pair of sites for each draw of fortnight weights; z [issue, site, case]."""
    block = np.arange(len(z)) // 14
    ok = np.isfinite(z)
    x = np.where(ok, z, 0).astype(float)
    ok = ok.astype(float)
    P = [
        np.stack(
            [np.einsum("aic,ajc->ij", u[block == k], v[block == k]) for k in range(block.max() + 1)]
        )
        for u, v in ((x, x), (x**2, ok), (x, ok), (ok, ok))
    ]
    xy, xx, mx, n = (np.tensordot(w, p, 1) for p in P)
    n = np.maximum(n, 1e-9)
    tr = lambda v: v.swapaxes(1, 2)  # noqa: E731
    cov = xy / n - mx * tr(mx) / n**2
    var = xx / n - (mx / n) ** 2
    return cov / np.sqrt(np.maximum(var * tr(var), 1e-12))


def main():
    h, w = hierarchy(), np.random.default_rng(3).exponential(size=(300, 29))
    w = np.vstack([np.ones(29), w])
    i, j, km, kinds = pairs(h)
    names = sys.argv[1:] or sorted(p.name for p in (RAM / "scores").iterdir() if p.is_dir())
    rows, far = [], []
    for name in names:
        z = scores(h, name)  # kept on disk after the first call
        if z is None:
            continue
        x = z.reshape(len(z), z.shape[1], 7, 48)
        n = np.isfinite(x).sum(-1)
        level = np.where(n >= 24, np.nansum(x, -1) / np.maximum(n, 1), np.nan)
        shape = (x - level[..., None])[..., ::4].reshape(len(z), z.shape[1], -1)
        for part, v in (("level", level), ("shape", shape)):
            r = correlation(v, w)[:, i, j]
            for k, use in kinds.items():
                m = r[:, use].mean(1)
                rows.append((name, part, k, use.sum(), m[0], *np.percentile(m[1:], [2.5, 97.5])))
            d = r[:, kinds["same trust"]].mean(1) - r[:, ~kinds["same trust"]].mean(1)
            rows.append(
                (
                    name,
                    part,
                    "same trust minus all others",
                    0,
                    d[0],
                    *np.percentile(d[1:], [2.5, 97.5]),
                )
            )
            for lo, hi in zip(BINS[:-1], BINS[1:], strict=True):
                use = ~kinds["same trust"] & (km >= lo) & (km < hi)
                m = r[:, use].mean(1)
                far.append(
                    (name, part, lo, hi, use.sum(), m[0], *np.percentile(m[1:], [2.5, 97.5]))
                )
    t = pd.DataFrame(rows, columns=["run", "part", "pairs", "n", "correlation", "lo", "hi"])
    d = pd.DataFrame(
        far, columns=["run", "part", "km_from", "km_to", "n", "correlation", "lo", "hi"]
    )
    for x, file in ((t, "shared_errors.csv"), (d, "shared_distance.csv")):
        if sys.argv[1:] and (OUT / file).exists():  # keep the other runs
            old = pd.read_csv(OUT / file)
            x = pd.concat([old[~old.run.isin(names)], x])
        x.to_csv(OUT / file, index=False)
    print(t.round(3).to_string())
    print(d.round(3).to_string())


if __name__ == "__main__":
    main()

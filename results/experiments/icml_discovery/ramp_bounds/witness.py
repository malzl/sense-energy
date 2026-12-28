"""Show when the CDF of a feasible unprotected forecast is impossible with peak protection."""

import sys
import pandas as pd
import numpy as np
from check import ROOT, TASKS, CACHE, bounds

sys.path.insert(0, str(ROOT.parent / "preserved"))
from repair import laws, KEY, targets, configure
from budgeted import floor

J = ROOT.parent


def mixture(x, w):
    n, k, m = x.shape
    v = x.reshape(n, -1)
    j = v.argsort(1)
    p = np.repeat(w / m, m)[j]
    return np.take_along_axis(v, j, 1), p


def audit(task):
    meta = pd.read_csv(CACHE / f"chronos_{task}_test_meta.csv")
    h = np.load(CACHE / f"chronos_{task}_test_x.npz")["h"]
    w = (1.0 / meta.groupby("j").j.transform("count") / meta.j.nunique()).to_numpy()
    scalar = np.load(CACHE / f"{task}_scalar_cdf.npz")
    t = pd.read_csv(J / "schedules" / f"{task}_chronos_weights.csv").set_index("method")
    modes = ("free", "budget")
    values = {}
    for mode in modes:
        a = t.loc[mode, list(KEY)].to_numpy(float)
        a /= a.sum()
        v = []
        for lo in range(0, len(h), 96):
            z = h[lo : lo + 96]
            c = -np.inf if mode == "free" else np.nextafter(z.max(-1) - floor(z, 0.4), np.inf)
            s = []
            for p in laws(z, c, lo + 1709):
                np.testing.assert_array_equal(np.sort(p, 1), np.sort(z, 1))
                s.append(targets(p)[:, :, 2])
            v.append(np.stack(s, 1))
        v = np.concatenate(v)
        if mode == "free":
            options = v
        values[mode] = mixture(v, a)
    values["scalar"] = scalar["x"], scalar["p"]
    rows = []
    for label in ("budget", "power"):
        floor0 = floor(h, 0.4) if label == "budget" else np.maximum(0.0, h.max(-1) - 0.2)
        tv = [0.0, 0.005, 0.01]
        n = len(h)
        stats = np.zeros((n, len(tv), 5))
        for i, z in enumerate(h):
            # Union of actual knots for the two laws whose feasibility is in question.
            knots = np.unique(np.concatenate([v[i, p[i] > 1.0e-11] for v, p in values.values()]))

            def cdf(key):
                v, m = values[key]
                return np.r_[0.0, np.cumsum(m[i])][np.searchsorted(v[i], knots, side="right")]

            unp = cdf("free")
            orig = cdf("scalar")
            exact = cdf("budget")
            att = np.maximum(unp, (options[i, :, :, None] <= knots).mean(1).max(0))
            b = bounds(
                np.ascontiguousarray(z.T), floor0[i], np.concatenate([knots + a for a in tv])
            ).reshape(len(tv), len(knots), 3)
            for k, eps in enumerate(tv):
                mx = b[k, :, 2]
                if label == "budget":
                    assert (exact <= mx + 1.0e-8).all()
                stats[i, k] = np.maximum(
                    0.0,
                    [
                        (unp - mx).max(),
                        (unp - b[k, :, 0]).max(),
                        (np.minimum(orig, att) - mx).max(),
                        (orig - mx).max(),
                        (np.minimum(orig, unp) - mx).max(),
                    ],
                )
        saved = np.load(CACHE / f"bound_{task}_{label}.npy")
        np.testing.assert_allclose(stats[:, :, 3], saved[:, [0, 2, 3], 2], atol=1.0e-7, rtol=0.0)
        for k, eps in enumerate(tv):
            for j, name in enumerate(
                (
                    "free",
                    "free_clipping_only",
                    "scalar_with_witness",
                    "scalar",
                    "scalar_with_fitted_witness",
                )
            ):
                d = stats[:, k, j]
                rows.append(
                    dict(
                        task=task,
                        origins=n,
                        limit=label,
                        slack_points=eps * 100,
                        law=name,
                        gap=100 * w @ d,
                        incompatible=(d > 1.0e-7).sum(),
                        share=100 * w @ (d > 1.0e-7),
                        gap5=(d > 0.05 - 1.0e-7).sum(),
                        gap10=(d > 0.10 - 1.0e-7).sum(),
                    )
                )
        print(
            task,
            label,
            [(r["law"], r["incompatible"], r["gap5"]) for r in rows[-15:-10]],
            flush=True,
        )
    pd.DataFrame(rows).to_csv(ROOT / f"{task}_witness.csv", index=False)


if __name__ == "__main__":
    configure()
    for task in sys.argv[1:] or TASKS:
        audit(task)

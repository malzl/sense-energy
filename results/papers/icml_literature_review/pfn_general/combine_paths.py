"""Preserve local changes when combining a path forecaster and a quantile forecaster.
Run on CPU. Only public task scores and aggregate results are written to disk.
"""

import numpy as np
import pandas as pd
from base_forecasts import expand
from experiments import HERE, affine, crps, extra, primary, weights
from scipy.ndimage import gaussian_filter1d
from streams import arrange, hospital, public, quantiles


def assign(y, q):
    # q is sorted across the ensemble. Allocation minimises quadratic transport cost.
    return np.take_along_axis(q, y.argsort(1, kind="stable").argsort(1), axis=1)


def translate(x, q, M, include=True):
    # Each path has an unknown constant displacement. For every coordinate,
    # match sorted values. Then solve the scalar least-squares problem exactly.
    m = x.shape[-1]
    r = len(M)
    mult = np.r_[np.ones(m), M.sum(1), np.ones(r)]
    a = expand(x, M) / mult
    values = q / mult
    w = np.r_[np.ones(m) / m, np.ones(r) / r, np.ones(r) / r] / 3
    if not include:
        w[:] = 0
        w[m] = w[m + r] = 0.5
    delta = np.zeros(x.shape[:2] + (1,))
    prev = np.inf
    for _ in range(10):
        desired = assign(a + delta, values)
        offset = desired - a
        loss = (((delta - offset) ** 2) @ w).mean()
        assert loss <= prev + max(1e-8, loss * 1e-6)
        prev = loss
        delta = (offset @ w)[..., None]
    return x + delta


def smooth(x, q, M, penalty):
    # Second-stage interpolation of displacements in time. Hold extreme index
    # and quantile allocations fixed within each update. Smooth the increment
    # by inverting I+penalty*D'D, the precision of a first-difference penalty.
    m = x.shape[-1]
    r = len(M)
    A = M / M.sum(1)[:, None]
    D = np.diff(np.eye(m), axis=0)
    K = np.linalg.inv(np.eye(m) + penalty * D.T @ D)
    out = x.copy()
    for _ in range(8):
        y = expand(out, M)
        b = assign(y, q) - y
        d = b[:, :, :m].copy()
        d += (b[:, :, m : m + r] / M.sum(1)) @ A * (m / r)
        count = np.ones_like(d) + (A.sum(0) * (m / r))
        for j, row in enumerate(M):
            k = np.where(row, out, -np.inf).argmax(-1)[..., None]
            v = np.take_along_axis(d, k, axis=2) + (m / r) * b[:, :, m + r + j, None]
            np.put_along_axis(d, k, v, axis=2)
            np.put_along_axis(count, k, np.take_along_axis(count, k, axis=2) + (m / r), axis=2)
        out += 0.65 * ((d / count) @ K)
    return out


def exact(x, q, penalty=4.0):
    """Block coordinate descent on ordered marginals. Alternate even and odd times."""
    m = x.shape[-1]
    y = assign(x, q)

    def energy(u):
        return (u**2).sum() + penalty * (np.diff(u, axis=-1) ** 2).sum()

    initial = energy(y - x)
    count = np.r_[1, np.full(m - 2, 2), 1]
    for _ in range(6):
        for i in [0, 1]:
            delta = y - x
            neighbor = np.pad(delta, ((0, 0), (0, 0), (1, 1)))
            center = x + penalty * (neighbor[:, :, 2:] + neighbor[:, :, :-2]) / (
                1 + penalty * count
            )
            y[:, :, i::2] = assign(center[:, :, i::2], q[:, :, i::2])
    assert energy(y - x) <= initial * (1 + 1e-8) + 1e-6
    np.testing.assert_array_equal(np.sort(y, axis=1), q)
    return y


def paths(g):
    ix = g["subset"]
    n = g["path"].shape[1]
    y = g["y"][ix]
    z = arrange(g["q"][ix], g["pit"][ix], n)
    q = quantiles(g["q"][ix], n)
    M = g["M"]
    r, m = M.shape
    x = g["path"]
    B = z[:, :, :m]
    s = g["source"] == "SENSE"
    out = {
        "Historical ranks": B,
        "PathFM": x,
        "Historical affine": affine(z, m, r),
        "PathFM ranks": assign(x, q[:, :, :m]),
        "Recent": g["recent"][ix],
    }
    if s:
        x = x.clip(min=0)
    mu = x.mean(-1, keepdims=True)
    pk = x.max(-1, keepdims=True)
    mt = assign(mu, q[:, :, m : m + 1]) / m
    pt = assign(pk, q[:, :, m + r : m + r + 1])
    out["Match mean"] = x + (mt - mu)
    out["Match peak"] = x + (pt - pk)
    out["Match both"] = translate(x, q, M, False)
    out["Match all"] = translate(x, q, M)
    adj = np.where(pk - mu > 1.0e-10, (pt - mt).clip(min=0) / (pk - mu).clip(min=1.0e-10), 1.0)
    out["PathFM affine"] = mt + (x - mu) * adj
    out["Shift history"] = translate(B, q, M)
    out["Smooth history"] = smooth(B, q, M, 4.0)
    out["Local"] = smooth(x, q, M, 0.0)
    out["Smooth"] = smooth(x, q, M, 4.0)
    out["Average paths"] = 0.5 * (x + assign(x, q[:, :, :m]))
    x0 = g["path"]
    yr = out["PathFM ranks"]
    cal = yr - x0
    out["Exact"] = exact(x0, q[:, :, :m])
    out["Gaussian"] = x0 + gaussian_filter1d(cal, 1.5, axis=-1)
    out["Gaussian ranks"] = assign(out["Gaussian"], q[:, :, :m])
    sd = x0.std(axis=1, keepdims=True)
    mu = x0.mean(axis=1, keepdims=True)
    out["Location"] = x0 + (yr - x0).mean(axis=1, keepdims=True)
    out["Moments"] = yr.mean(1, keepdims=True) + (x0 - mu) * yr.std(1, keepdims=True) / sd.clip(
        min=1e-9
    )
    D = np.diff(np.eye(m), axis=0)
    out["Smooth steps"] = x0 + cal @ np.linalg.inv(np.eye(m) + 4 * D.T @ D)
    prior = g["pit"][ix, -n:, :m] - 0.5
    prior -= prior.mean(axis=1, keepdims=True)
    prior /= np.linalg.norm(prior, axis=1, keepdims=True).clip(min=1e-9)
    cov = prior.transpose(0, 2, 1) @ prior
    a, v = np.linalg.eigh(cov)
    root = (v * np.sqrt(a.clip(min=0))[:, None]) @ v.transpose(0, 2, 1)
    out["Dual ranks"] = assign(x0 + cal @ root, q[:, :, :m])
    # Exchange independent groups of samples by rank. All marginal values stay fixed.
    swap = []
    rng = np.random.default_rng(411)
    for i in range(6):
        a, b = np.split(x[:, rng.permutation(n)], 2, axis=1)
        name = f"Swap {i}"
        out[name] = np.concatenate(
            [assign(a, np.sort(b, axis=1)), assign(b, np.sort(a, axis=1))], axis=1
        )
        np.testing.assert_array_equal(np.sort(x, axis=1), np.sort(out[name], axis=1))
        swap.append(name)
    for name in ["Match mean", "Match peak", "Match both", "Match all"]:
        np.testing.assert_allclose(np.diff(out[name], axis=2), np.diff(x, axis=2), atol=2.0e-8)
    if s:
        out = {k: a.clip(min=0) for k, a in out.items()}
    xy = {k: primary(v) for k, v in out.items()}
    # Extra draws from a probability mixture, and expectation over balanced subsets.
    these = ["Historical affine", "PathFM"]
    xy["Mixture"] = np.concatenate([xy[k] for k in these], axis=1)
    xy["Direct"] = np.concatenate(
        [q[:, :, :m], q[:, :, m : m + 1] / m, q[:, :, m + r : m + r + 1]], axis=-1
    )
    metrics = {}
    obs = primary(y)
    unseen = extra(y)
    for k, v in xy.items():
        score = crps(v, obs)
        metrics[k] = {
            "combined": score @ weights(m),
            "step": score[:, :m].mean(-1),
            "sum": score[:, m],
            "peak": score[:, m + 1],
        }
        if k != "Direct":
            tp = extra(v[:, :, :m])
            more = crps(tp, unseen)
            metrics[k].update(
                dict(
                    zip(
                        [
                            "unseen_max",
                            "unseen_mean",
                            "ramp",
                            "two_period_peak",
                            "peak_time",
                            "near_peak",
                        ],
                        more.T,
                    )
                )
            )
            # The six queries have identical units. Three are not inputs.
            # Retain this only as a diagnostic alongside all individual scores.
            metrics[k]["six"] = np.column_stack(
                [
                    metrics[k][i]
                    for i in ["step", "sum", "peak", "ramp", "unseen_mean", "two_period_peak"]
                ]
            ).mean(1)
    metrics["Swapped"] = {k: np.mean([metrics[f][k] for f in swap], 0) for k in metrics["PathFM"]}
    for k in swap:
        del metrics[k]
    # For equal weights, replacing each component by a random half-sample adds
    # one quarter of its half mean pairwise distance divided by n-1 to E[CRPS].
    dd = {}
    for key in these:
        v = xy[key]
        a = extra(v[:, :, :m])
        dd[key] = (
            np.abs(v - obs[:, None]).mean(1) - crps(v, obs),
            np.abs(a - unseen[:, None]).mean(1) - crps(a, unseen),
        )
    d, e = [(x + y) * 0.25 / (n - 1) for x, y in zip(*dd.values())]
    add = dict(combined=d @ weights(m), step=d[:, :m].mean(-1), sum=d[:, m], peak=d[:, m + 1])
    add.update(
        dict(
            zip(
                ["unseen_max", "unseen_mean", "ramp", "two_period_peak", "peak_time", "near_peak"],
                e.T,
            )
        )
    )
    add["six"] = np.column_stack(
        [add[i] for i in ["step", "sum", "peak", "ramp", "unseen_mean", "two_period_peak"]]
    ).mean(1)
    metrics["Mixture equal"] = {k: v + add[k] for k, v in metrics["Mixture"].items()}
    return {
        "metrics": metrics,
        "name": g["name"],
        "group": g["group"],
        "source": g["source"],
        "dates": g["dates"][ix],
        "draws": n,
    }


def report(data):
    src = data[0]["source"]
    codes = pd.factorize(np.array([g["group"] for g in data]))[0]
    rng = np.random.default_rng(4137)
    w = rng.exponential(size=(3999, codes.max() + 1))[:, codes]
    w /= w.sum(1, keepdims=True)
    wday = rng.exponential(size=(len(w), 25))
    result = []
    for metric in data[0]["metrics"]["PathFM"]:
        names = [k for k, d in data[0]["metrics"].items() if metric in d]
        units = np.stack([np.array([g["metrics"][k][metric].mean() for k in names]) for g in data])
        assert (units >= -1.0e-8).all() and np.isfinite(units).all()
        scores = np.log(units.clip(min=1.0e-12))
        avg = scores.mean(0)
        if src.startswith("SENSE"):
            z = np.zeros((len(w), len(names)))
            for i, g in enumerate(data):
                sums = np.stack(
                    [
                        np.bincount(g["dates"] // 14, weights=g["metrics"][k][metric], minlength=25)
                        for k in names
                    ],
                    1,
                )
                z += np.log((wday @ sums).clip(min=1.0e-12)) * w[:, i, None]
        else:
            z = w @ scores
        for b in names:
            j = names.index(b)
            ci = np.percentile(100 * (1 - np.exp(z - z[:, j, None])), [2.5, 97.5], axis=0)
            gain = 100 * (1 - np.exp(avg - avg[j]))
            for i, k in enumerate(names):
                result.append(
                    dict(
                        source=src,
                        units=len(units),
                        draws=data[0]["draws"],
                        cases=sum(len(g["dates"]) for g in data),
                        metric=metric,
                        method=k,
                        reference=b,
                        gain=gain[i],
                        lo=ci[0, i],
                        hi=ci[1, i],
                        wins=int((scores[:, i] < scores[:, j] - 1e-10).sum()),
                    )
                )
    df = pd.DataFrame(result)
    df.to_csv(HERE / (src + "_transfer.csv"), index=False, float_format="%.6f")
    print(
        src,
        df[df.reference.eq("PathFM")]
        .pivot(index="method", columns="metric", values="gain")
        .round(2)
        .to_string(),
        flush=True,
    )
    if src.startswith("Public"):
        pd.DataFrame(
            [
                dict(
                    name=g["name"],
                    family=g["group"],
                    method=k,
                    cases=len(g["dates"]),
                    **{m: v.mean() for m, v in d.items()},
                )
                for g in data
                for k, d in g["metrics"].items()
            ]
        ).to_csv(HERE / (src.lower() + "_transfer_raw.csv"), index=False, float_format="%.10g")


if __name__ == "__main__":
    for stream in (public, hospital):
        report([paths(g) for g in stream()])

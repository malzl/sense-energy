"""Can ensemble spread improve the existing Chronos-3 temperature forecast distribution?
Fit nested location and dispersion adjustments by CRPS, using earlier dates exclusively.
"""

import sys

import evaluate
import numpy as np
import pandas as pd
from evaluate import compare
from numba import njit
from response import DAY, LEVELS, ROOT, TEST, V2, G, crps13
from scipy.optimize import minimize
from simulate import LARGE, OUT, V2_RESPONSE

sys.path.insert(0, str(ROOT / "results/papers/clinical_forecasting/hierarchy"))
from multiprocessing import get_context

from _paths import interpolate


@njit(cache=True)
def objective(par, e, x, u, extra, weights, prob):
    # Residual quantile curve with constant tails. Exact derivatives away from atoms.
    loss = 0.0
    g1 = 0.0
    g2 = 0.0
    g3 = 0.0
    a, b, c = par
    for i in range(len(e)):
        scale = b + c * extra[i]
        t = (e[i] - a * u[i]) / scale
        weighted_quantiles = 0.0
        integral = 0.0
        p = 0.0
        for k in range(14):
            lo = prob[k]
            hi = prob[k + 1]
            left = x[i, max(k - 1, 0)]
            right = x[i, min(k, 12)]
            w = hi - lo
            weighted_quantiles += w * (
                (2.0 - lo - hi) * left + ((1.0 - lo) - 2.0 * w / 3.0) * (right - left)
            )
            if t >= right:
                p += w
                integral += w * (left + right) / 2
            elif t > left:
                mass = (t - left) / (right - left) * w
                p += mass
                integral += mass * (left + t) / 2
        ds = weighted_quantiles - 2 * integral
        loss += weights[i] * (scale * ds + (e[i] - a * u[i]) * (2 * p - 1))
        g1 += weights[i] * u[i] * (1.0 - 2 * p)
        g2 += weights[i] * ds
        g3 += weights[i] * extra[i] * ds
    return loss, np.array([g1, g2, g3])


def fit(name):
    sd, extra_test = features[name]
    extra = sd / u
    if name.endswith("_cap"):
        extra = np.minimum(extra, 5)
    normalizer = max(1e-7, extra.mean())
    args = (e, x, u, extra / normalizer, weights, prob)
    start = [0.0, 1.0, 0.0]
    result = minimize(
        objective,
        start,
        args=args,
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None), (0.05, None), (0, None)],
        options=dict(ftol=1.0e-13, gtol=1.0e-9),
    )
    assert result.success
    return name, (*result.x[:2], result.x[2] / normalizer)


def peak_q(q, truth, meta):
    profiles = np.full((len(q), 13), np.nan)
    dates = (meta.day - pd.Timestamp("2024-06-01")).dt.days.to_numpy()
    idx = np.flatnonzero((~meta.clock_change).to_numpy() & np.isfinite(truth).all(1))
    js = meta.j.to_numpy()
    k = 28
    p = (np.arange(k) + 0.5) / k
    for j in range(77):
        i = idx[js[idx] == j]
        i = i[np.argsort(dates[i])]
        d = dates[i]
        # At test start, the historical-rank benchmark used previous test days only.
        end = np.searchsorted(d, d - 2, side="right")
        t = np.flatnonzero(end >= k)
        donor = end[t, None] + np.arange(-k, 0)
        use = meta.day.to_numpy()[i] >= TEST.to_datetime64()
        mask = use[t] == use[donor[:, 0]]
        t = t[mask]
        donor = donor[mask]
        r = (truth[i] - q[i, :, 6]) / np.maximum(0.01, q[i, :, 11] - q[i, :, 1])
        rank = r[donor].transpose(0, 2, 1).argsort(-1, kind="stable").argsort(-1)
        vals = np.take_along_axis(interpolate(p, LEVELS, q[i[t]]), rank, axis=-1)
        profiles[i[t]] = interpolate(LEVELS, p, np.sort(vals.max(1), axis=1))
    return profiles


def run():
    global features, weights, e, x, u, prob
    early = pd.read_parquet(V2 / "inputs/confirm.parquet")
    late = pd.read_parquet(V2 / "cases/d01.parquet").query("eligible and split=='test'")
    frame = pd.concat([early, late], ignore_index=True)
    s = pd.read_csv(V2 / "roster.csv").sort_values("j").scale_kwh.to_numpy()
    scale = s[frame.j.to_numpy()]
    with np.load(V2 / "panel.npz") as data:
        obs = (
            data["y"][
                frame["first"].to_numpy()[:, None] + np.arange(48), frame.j.to_numpy()[:, None]
            ].astype(float)
            / scale[:, None]
        )
    q = (
        np.concatenate(
            [
                np.load(V2 / f"forecasts/{kind}/large_c32768_temp.npy")
                for kind in ["confirm_d01", "d01"]
            ]
        ).astype(float)
        / scale[:, None, None]
    )
    peak = peak_q(q, obs, frame)
    full = np.isfinite(peak[:, 0]) & frame.day.ge(TEST).to_numpy()
    assert full.sum() == 21240
    base_score = 100 * crps13(obs[full].max(1), peak[full])
    assert (
        abs(pd.Series(base_score).groupby(frame.j.to_numpy()[full]).mean().mean() - 13.33378044)
        < 1e-6
    )
    m = np.load(OUT / "moments.npz")
    ix, d, j = m["ix"], m["d"], m["j"]
    with np.load(V2_RESPONSE) as data:
        rows = data["row"][ix]
        conversion = data["conversion"][ix] / 100
        test = data["test"][ix]
    with np.load(OUT / "inputs/panel.npz") as data:
        sd = np.sqrt(data["raw"][d, j].astype(float).var(-1, ddof=1).mean(1))
    np.testing.assert_array_equal(frame.day.to_numpy()[rows], DAY[d])
    np.testing.assert_array_equal(frame.j.to_numpy()[rows], j)
    evaluate.dstart = DAY.get_loc(TEST)
    evaluate.nd = len(DAY) - evaluate.dstart
    prob = np.r_[0, LEVELS, 1]
    result = []
    contrasts = []
    for target in ["peak", "half_hour"]:
        if target == "peak":
            curves = peak[rows, None, :]
            values = obs[rows].max(1, keepdims=True)
            group = np.array([4])
        else:
            curves = q[rows]
            values = obs[rows]
            group = G[:-1]
        ri, h = np.nonzero(np.isfinite(values) & np.isfinite(curves[:, :, 0]))
        val = ~test[ri]
        y = values[ri, h]
        forecasts = curves[ri, h]
        unit = np.maximum(0.04, (forecasts[:, 11] - forecasts[:, 1]) / 2.563103131)
        diff = forecasts - forecasts[:, 6, None]
        weights = 1 / np.bincount(j[ri[val]])[j[ri[val]]]
        weights /= weights.sum()
        x = diff[val]
        u = unit[val]
        e = (y - forecasts[:, 6])[val]
        features = {}
        climate = np.bincount(j[~test], weights=sd[~test]) / np.bincount(j[~test])
        for name in [
            "no_spread",
            "constant",
            "site_climate",
            "temperature_sd",
            "temperature_sd_cap",
            "constant_cap",
            "raw",
            "ecc_q",
            LARGE,
        ]:
            if name == "no_spread":
                z = np.zeros(len(y))
            elif name.startswith("temperature_sd"):
                z = sd[ri]
            elif name == "site_climate":
                z = climate[j[ri]]
            elif name.startswith("constant"):
                z = np.full(len(y), sd[~test].mean())
            else:
                z = m[name][ri, group[h], 1] * conversion[ri]
            features[name] = (z[val], z[~val])
        # Check the CRPS and the gradient against independent numerical calculations.
        init = np.array([0.094, 1.08, 0.22])
        args = (
            e[:1000],
            x[:1000],
            u[:1000],
            features["ecc_q"][0][:1000] / u[:1000],
            np.full(1000, 0.001),
            prob,
        )
        value, gr = objective(init, *args)
        pred = init[0] * args[2][:, None] + args[1] * (init[1] + init[2] * args[3][:, None])
        np.testing.assert_allclose(value, crps13(args[0], pred).mean(), atol=1e-10)
        num = np.array(
            [
                (objective(init + v, *args)[0] - objective(init - v, *args)[0]) / 2e-6
                for v in np.eye(3) * 1e-6
            ]
        )
        np.testing.assert_allclose(gr, num, atol=5e-6)
        with get_context("fork").Pool(5) as pool:
            solutions = dict(pool.map(fit, features))
        solutions["original"] = (0.0, 1.0, 0.0)
        scores = {}
        take = ri[~val]
        ix0 = (d[take] - evaluate.dstart) * 77 + j[take]

        def mat(v, ix0=ix0):
            return np.bincount(ix0, weights=v, minlength=evaluate.nd * 77).reshape(evaluate.nd, 77)

        count = mat(None)
        for k, (a, b, c) in solutions.items():
            ratio = features.get(k, features["no_spread"])[1] / unit[~val]
            if k.endswith("_cap"):
                ratio = np.minimum(5, ratio)
            est = forecasts[~val, 6] + a * unit[~val]
            pred = np.maximum(0.0, est[:, None] + diff[~val] * (b + c * ratio[:, None]))
            scores[k] = mat(100 * crps13(y[~val], pred))
            coverage = mat(100 * ((y[~val] >= pred[:, 1]) & (y[~val] <= pred[:, 11])))

            def avg(x, count=count):
                return (x.sum(0) / count.sum(0)).mean()

            result.append(
                dict(
                    target=target,
                    method=k,
                    crps=avg(scores[k]),
                    cover=avg(coverage),
                    n=int(count.sum()),
                    scale=b,
                    offset=a,
                    coefficient=c,
                    validation=int(val.sum()),
                )
            )
        for k, b in [
            ("no_spread", "original"),
            ("constant", "original"),
            ("temperature_sd", "original"),
            ("temperature_sd", "no_spread"),
            ("temperature_sd", "constant"),
            ("temperature_sd", "site_climate"),
            ("temperature_sd_cap", "constant_cap"),
            ("constant", "no_spread"),
            ("site_climate", "no_spread"),
            (LARGE, "constant"),
            ("ecc_q", "constant"),
            (LARGE, "temperature_sd"),
            ("raw", "no_spread"),
            ("ecc_q", "no_spread"),
            (LARGE, "no_spread"),
            (LARGE, "ecc_q"),
        ]:
            for block in (7, 14, 28):
                contrasts.append(
                    dict(
                        target=target,
                        method=k,
                        reference=b,
                        block=block,
                        **compare(scores[k] - scores[b], count, block),
                    )
                )
    pd.DataFrame(result).to_csv(OUT / "chronos_spread.csv", index=False)
    pd.DataFrame(contrasts).to_csv(OUT / "chronos_spread_pairs.csv", index=False)
    print(pd.DataFrame(result).round(5).to_string(index=False))


if __name__ == "__main__":
    run()

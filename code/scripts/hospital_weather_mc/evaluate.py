# ruff: noqa: E402
# Configure the numerical libraries or the path to the study code before imports.
"""Matched forecast comparison. Only pre-test energy readings enter downstream calibration."""

import os

for v in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[v] = "1"
import json
from multiprocessing import get_context

import numpy as np
import pandas as pd
from response import DAY, LEVELS, STOP, TEST, V2, G, crps13
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
from simulate import LARGE, MEDIUM, METHODS, OUT, SMALL, V2_RESPONSE

CUT = ndtri(LEVELS)


def calibrate(e, u, v, site, learn_spread=True):
    """Minimise CRPS of normal forecast, pre-test only. Fit offset, noise scale and weather scale."""
    weights = 1 / np.bincount(site)[site]
    weights /= weights.sum()
    # Condition number of spread differs between degree-C and load inputs
    ratio = np.mean(v) / np.mean(u)
    learn = learn_spread and ratio > 1e-8
    var = (v / ratio) ** 2 if learn else np.zeros_like(u)

    def obj(param):
        a, b, c = param
        sig = np.sqrt(b * u * u + c * var)
        z = (e - a * u) / sig
        cdf = 2 * ndtr(z) - 1
        g = np.sqrt(2 / np.pi) * np.exp(-0.5 * z * z) - 1 / np.sqrt(np.pi)
        val = weights @ (sig * (z * cdf + g))
        ds = weights * g * 0.5 / sig
        return val, np.array([-(weights * u) @ cdf, ds @ (u * u), ds @ var])

    opt = minimize(
        obj,
        [0, 1, 0.05 if learn else 0],
        bounds=[(None, None), (0.0001, None), (0, None)],
        method="L-BFGS-B",
        jac=True,
        options=dict(ftol=1.0e-12, gtol=1.0e-8, maxls=50),
    )
    assert opt.success and np.isfinite(opt.fun)
    a, b, c = opt.x
    return np.array([a, np.sqrt(b), np.sqrt(c) / ratio if learn else 0.0])


def estimate(task):
    name, target = task
    peak = target == "peak"
    sel = 48 if peak else slice(0, 48)
    mask = np.isfinite(truth[:, sel])
    grid = 4 if peak else G[:-1]
    rawname = {"raw_location": "raw", "mean_spread": "mean"}.get(name, name)
    a = raw[rawname]
    center = offset[:, sel] + a[:, grid, 0]
    sd = a[:, grid, 1]
    if name == "mean_spread":
        sd = weather_sd if peak else np.broadcast_to(weather_sd[:, None], center.shape)
    if name == "raw_location":
        sd = np.zeros_like(center)
    train = (~test if peak else ~test[:, None]) & mask
    train_site = j[np.where(train)[0]]
    pars = calibrate((truth[:, sel] - center)[train], spread[:, sel][train], sd[train], train_site)
    return name, target, pars


def losses(task):
    method, target, version = task
    peak = target == "peak"
    sel = 48 if peak else slice(0, 48)
    grid = 4 if peak else G[:-1]
    y = truth[test, sel]
    mask = np.isfinite(y)
    if method in ("chronos_temperature", "calendar"):
        q = archive[method][mask]
    elif version == "mixture":
        q = mix[method][test][mask]
    else:
        rawname = {"raw_location": "raw", "mean_spread": "mean"}.get(method, method)
        t = raw[rawname][test]
        center = offset[test, sel] + t[:, grid, 0]
        u = spread[test, sel]
        v = t[:, grid, 1]
        if method == "raw_location":
            v = np.zeros_like(center)
        if method == "mean_spread":
            v = weather_sd[test] if peak else np.broadcast_to(weather_sd[test, None], center.shape)
        if version == "conditional":
            a, b, _ = parameters["verified", target]
            c = 1.0
        elif version == "calibrated":
            a, b, c = parameters[method, target]
        elif version == "weather_only":
            a = b = 0.0
            c = 1.0
        else:
            raise ValueError(version)
        q = np.maximum(0, (center + a * u)[mask, None] + np.hypot(u * b, v * c)[mask, None] * CUT)
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= -1e-9).all()
    loss = crps13(y[mask], q)
    coverage = (q[:, 1] <= y[mask]) & (y[mask] <= q[:, -2])
    s = np.where(mask)[0]
    idx = (d[test] - dstart) * 77 + j[test]
    cell = idx[s]

    def group(v):
        return np.bincount(cell, weights=v, minlength=nd * 77).reshape(nd, 77)

    return task, (group(loss * conversion[test][s]), group(100 * coverage), group(np.ones(len(s))))


def compare(values, counts, blockdays):
    den = counts.sum(0)
    assert np.all(den > 0)
    n = (nd + blockdays - 1) // blockdays
    w = np.random.default_rng(413).multinomial(n, np.full(n, 1 / n), 3999)

    def pool(x):
        return np.add.reduceat(x, np.flatnonzero(np.arange(nd) % blockdays == 0), axis=0)

    denom = w @ pool(counts)
    keep = (denom > 0).all(1)
    sites = values.sum(0) / den
    samples = ((w[keep] @ pool(values)) / denom[keep]).mean(1)
    low, high = np.quantile(samples, [0.025, 0.975])
    left = den - pool(counts)
    avail = np.all(left > 0, axis=1)
    amount = ((values.sum(0) - pool(values))[avail] / left[avail]).mean(1)
    return dict(
        delta=sites.mean(),
        lo=low,
        hi=high,
        win_sites=int((sites < 0).sum()),
        n_draws=int(keep.sum()),
        omit_min=amount.min(),
        omit_max=amount.max(),
        n=int(den.sum()),
        sites=len(sites),
        dates=int((counts.sum(1) > 0).sum()),
    )


def compare_all(results):
    stats = []
    pairs = []
    strata = []
    for (name, target, version), (s, c, n) in results.items():
        stats.append(
            dict(
                target=target,
                method=name,
                version=version,
                crps=(s.sum(0) / n.sum(0)).mean(),
                cover=(c.sum(0) / n.sum(0)).mean(),
                cases=int(n.sum()),
                dates=int((n.sum(1) > 0).sum()),
                sites=int((n.sum(0) > 0).sum()),
            )
        )

    def pair(t, v, a, b, other=None):
        if (a, t, v) not in results or (b, t, other or v) not in results:
            return
        x, _, n = results[a, t, v]
        y, _, n2 = results[b, t, other or v]
        np.testing.assert_array_equal(n, n2)
        for k in (7, 14, 28):
            r = compare(x - y, n, k)
            pairs.append(
                dict(
                    target=t,
                    version=v,
                    method=a,
                    reference=b,
                    reference_version=other or v,
                    block=k,
                    **r,
                )
            )
        if (a, b) in [
            (LARGE, "ecc_q"),
            (LARGE, "mean"),
            ("ecc_q", "raw"),
            ("raw", "mean"),
            (LARGE, "raw"),
            (LARGE, "emos_mean"),
        ]:
            for group, mask in subsets.items():
                if np.any((n * mask).sum(0) == 0):
                    continue
                r = compare((x - y) * mask, n * mask, 14)
                strata.append(dict(target=t, version=v, method=a, reference=b, group=group, **r))

    for target in ["half_hour", "peak"]:
        for v in ["conditional", "calibrated", "mixture"]:
            for a, b in [
                ("mean", "control"),
                ("raw", "control"),
                ("raw", "mean"),
                ("raw", "raw_location"),
                ("raw_location", "mean"),
                ("mean_spread", "mean"),
                ("raw", "mean_spread"),
                ("emos_mean", "mean"),
                ("ecc_q", "emos_mean"),
                ("ecc_q", "raw"),
                ("ecc_q", "mean"),
                (SMALL, "ecc_q"),
                (LARGE, SMALL),
                (LARGE, MEDIUM),
                (LARGE, "ecc_q"),
                (LARGE, "ecc_mid"),
                ("ecc_mid", "ecc_q"),
                (LARGE, "raw"),
                (LARGE, "mean"),
                (LARGE, "emos_mean"),
                (LARGE, "mean_spread"),
                (LARGE, "ecc_repeat"),
                ("ecc_q", "break_ranks"),
            ]:
                pair(target, v, a, b)
        for a, b in [
            ("raw", "raw"),
            ("ecc_q", "ecc_q"),
            ("mean", "mean"),
            (LARGE, LARGE),
            ("raw", "ecc_q"),
            ("raw", LARGE),
        ]:
            pair(target, "calibrated", a, b, "conditional")
        for m in ["control", "mean", "raw", "ecc_q", LARGE]:
            for v in ["calibrated", "conditional"]:
                for b in ["calendar", "chronos_temperature"]:
                    pair(target, v, m, b, "archived")
    pair("weather", "empirical", "ecc_q", "raw")
    pd.DataFrame(stats).sort_values(["target", "version", "method"]).to_csv(
        OUT / "scores.csv", index=False, float_format="%.10f"
    )
    pd.DataFrame(pairs).to_csv(OUT / "paired.csv", index=False, float_format="%.10f")
    pd.DataFrame(strata).to_csv(OUT / "sensitivity.csv", index=False, float_format="%.10f")


def main():
    global \
        dstart, \
        nd, \
        parameters, \
        offset, \
        spread, \
        truth, \
        conversion, \
        test, \
        d, \
        j, \
        raw, \
        weather_sd, \
        archive, \
        mix, \
        subsets
    dstart = DAY.get_loc(TEST)
    nd = len(DAY) - dstart
    with np.load(OUT / "moments.npz") as data:
        raw = {k: data[k] for k in data.files}
        ix, d, j = raw["ix"], raw["d"], raw["j"]
    with np.load(V2_RESPONSE) as a:
        offset, spread, truth, conversion, test = [
            a[k][ix] for k in ("offset", "spread", "truth", "conversion", "test")
        ]
        np.testing.assert_array_equal(d, a["grid"][ix])
        np.testing.assert_array_equal(j, a["j"][ix])
        rows = a["row"][ix]
        calendar = a["baseline"][ix][test]
    assert (DAY[d[~test]] <= STOP).all() and (DAY[d[test]] >= TEST).all()
    with np.load(OUT / "inputs/panel.npz") as a:
        vals = a["raw"][d, j].astype(float)
    weather_sd = np.sqrt(vals.var(-1, ddof=1).mean(1))
    # Two subsets selected exclusively on weather information at issue.
    spread_cut = np.quantile(weather_sd[~test], 0.8)
    subsets = {}
    for label, valid in [
        ("high_spread", weather_sd >= spread_cut),
        ("other_spread", weather_sd < spread_cut),
    ]:
        m = np.zeros((nd, 77), bool)
        m[d[test] - dstart, j[test]] = valid[test]
        subsets[label] = m
    nt = int(np.load(V2 / "forecasts/confirm_d01/large_c32768_flag.npy", mmap_mode="r").shape[0])
    temp = np.load(V2 / "forecasts/d01/large_c32768_temp.npy", mmap_mode="r")[
        rows[test] - nt
    ].astype(float)
    cal = np.load(V2 / "forecasts/d01/large_c32768_flag.npy", mmap_mode="r")[
        rows[test] - nt
    ].astype(float)
    roster = pd.read_csv(V2 / "roster.csv").sort_values("j")
    denom = conversion[test] * roster.scale_kwh.to_numpy()[j[test]] / 100
    np.testing.assert_allclose(calendar, cal / denom[:, None, None], rtol=1e-8)
    archive = {"calendar": calendar, "chronos_temperature": temp / denom[:, None, None]}
    mix = {}
    if (OUT / "mixture.npz").exists():
        with np.load(OUT / "mixture.npz") as a:
            for k in ("ix", "d", "j"):
                np.testing.assert_array_equal(a[k], raw[k])
            mix = {k: a[k] for k in METHODS if k in a}
    names = METHODS + ["raw_location", "mean_spread"]
    with get_context("fork").Pool(10) as pool:
        pars = pool.map(estimate, [(name, t) for name in names for t in ["half_hour", "peak"]])
    parameters = {(k, t): p for k, t, p in pars}
    pd.DataFrame(
        [
            dict(name=k, target=t, offset=a, residual_scale=b, spread_factor=c)
            for k, t, (a, b, c) in pars
        ]
    ).to_csv(OUT / "fit.csv", index=False)
    print("Calibration complete", flush=True)
    tasks = [
        (m, t, v)
        for m in names
        if m != "verified"
        for t in ["half_hour", "peak"]
        for v in ("conditional", "calibrated")
        if v == "calibrated" or m != "mean_spread"
    ]
    tasks += [(k, "half_hour", "archived") for k in archive] + [(k, "peak", "mixture") for k in mix]
    tasks += [("raw", t, "weather_only") for t in ["half_hour", "peak"]]
    with get_context("fork").Pool(7) as pool:
        results = dict(pool.imap_unordered(losses, tasks))
    for name in ["raw", "ecc_q"]:
        loss = raw["weather_" + name][test]
        s, n = [np.zeros((nd, 77)) for _ in range(2)]
        s[d[test] - dstart, j[test]] = loss
        n[d[test] - dstart, j[test]] = 1
        results[name, "weather", "empirical"] = (s, n * np.nan, n)
    compare_all(results)
    meta = dict(
        calibration_site_days=int((~test).sum()),
        calibration_days=int(len(np.unique(d[~test]))),
        test_site_days=int(test.sum()),
        test_days=int(len(np.unique(d[test]))),
        test_half_hours=int(np.isfinite(truth[test, :48]).sum()),
        test_peaks=int(np.isfinite(truth[test, -1]).sum()),
        high_spread_threshold_c=float(spread_cut),
        start_day=str(TEST.date()),
        end_day=str(DAY[-1].date()),
    )
    (OUT / "sample.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    main()

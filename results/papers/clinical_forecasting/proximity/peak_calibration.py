"""Cross-site calibration of the forecast of each daily peak.

Use pretest data only to estimate quantiles. Reproduce the archived
daily peak and coincident peak comparisons before making any changes.
"""

from compute import (
    DRAWS,
    HERE,
    OUT,
    SEED,
    Path,
    crps13,
    load_panel,
    np,
    pd,
    sys,
    target_index,
    test_cases,
)

sys.path.insert(0, str(Path("results/papers/clinical_forecasting/hierarchy").resolve()))
import _paths as H  # noqa: E402

sys.path.remove(str(Path("results/papers/clinical_forecasting/hierarchy").resolve()))

K = 28
PROBS = (np.arange(K) + 0.5) / K


def extract(pre, kind, arm, a, r, features=False):
    c = pd.read_parquet(OUT / "inputs/confirm.parquet") if pre else test_cases(1)
    first = "2024-06-01" if pre else "2025-06-01"
    length = 364 if pre else 342
    part = "confirm_d01" if pre else "d01"
    q0 = np.load(OUT / f"forecasts/{part}/large_c32768_{arm}.npy", mmap_mode="r")
    y0 = a["y"][target_index(c), c.j.to_numpy()[:, None]].astype(float)
    c = c.assign(row=np.arange(len(c)), daynum=(c.day - pd.Timestamp(first)).dt.days)
    # No observation from 31 May 2025 is used in the correction for 1 June.
    c = c.loc[(c.daynum < length) & (c.observed == 48) & ~c.clock_change]
    groups = (
        [g.sort_values("j") for _, g in r.groupby("trust") if len(g) > 1]
        if kind == "trust"
        else [g for _, g in r.groupby("j")]
    )
    z = np.full((length, len(groups), 14), np.nan)
    shape = np.full((length, len(groups), 5), np.nan)
    denominators = []
    for i, g in enumerate(groups):
        scale = g.scale_kwh.to_numpy()
        denominators.append(scale.sum())
        subset = c[c.j.isin(g.j)]
        frame = (
            subset.pivot(index="daynum", columns="j", values="row").reindex(columns=g.j).dropna()
        )
        d = frame.index.to_numpy()
        rows = frame.to_numpy(int)
        obs = y0[rows]
        assert np.isfinite(obs).all()
        q = np.maximum(q0[rows].astype(float), 0)
        end = np.searchsorted(d, d - 2, side="right")
        current = np.flatnonzero(end >= K)
        donors = end[current, None] + np.arange(-K, 0)
        assert np.all(d[donors] <= d[current, None] - 2)
        err = (obs - q[..., 6]) / np.maximum(q[..., 11] - q[..., 1], 0.01 * scale[:, None])
        order = np.argsort(err[donors].transpose(0, 2, 3, 1), axis=-1, kind="stable")
        ranks = order.argsort(axis=-1)
        marg = H.interpolate(PROBS, H.TAU, q[current])
        paths = np.take_along_axis(marg, ranks, axis=-1)
        peak = np.sort(paths.sum(axis=1).max(axis=1), axis=1)
        truth = obs[current].sum(axis=1).max(axis=1)
        z[d[current], i, 0] = truth
        z[d[current], i, 1:] = H.interpolate(H.TAU, PROBS, peak)
        if features:
            # Inputs depend only on current forecasts and past joint ranks.
            # Forecast profile of total median imports, with width by slot.
            profile = np.sort(paths.sum(axis=1), axis=2)
            half = H.interpolate(H.TAU, PROBS, profile)
            daily = z[d[current], i, 1:]
            med = half[:, :, 6]
            half_width = half[:, :, 11] - half[:, :, 1]
            peak_width = np.maximum(daily[:, 11] - daily[:, 1], 0.01 * scale.sum())
            highest = med.max(axis=1)
            shape[d[current], i] = np.column_stack(
                [
                    np.log(peak_width / scale.sum()),
                    (daily[:, 6] - highest) / peak_width,
                    half_width.mean(axis=1) / peak_width,
                    (highest - med.mean(axis=1)) / peak_width,
                    (daily[:, 11] + daily[:, 1] - 2 * daily[:, 6]) / peak_width,
                ]
            )
    if features:
        return z, np.array(denominators), shape
    return z, np.array(denominators)


def weighted_quantiles(values, weights):
    order = np.argsort(values)
    w = weights[order]
    x = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    return np.interp(H.TAU, x, values[order])


def study(kind, arm, a, r):
    train, s = extract(True, kind, arm, a, r)
    test, sc = extract(False, kind, arm, a, r)
    assert np.array_equal(s, sc)
    # Every entity supplies the same total weight even when record length differs.
    y0 = train[..., 0]
    width = np.maximum(train[..., 12] - train[..., 2], 0.01 * s)
    errors = (y0 - train[..., 7]) / width
    valid = np.isfinite(errors)
    n = valid.sum(axis=0)
    print(kind, arm, "calibration days", n.sum(), n.min(), n.max(), flush=True)
    assert min(n) >= 28
    weights = np.broadcast_to(1 / n, errors.shape)

    def group(choose):
        keep = valid & choose[None, :]
        return weighted_quantiles(errors[keep], weights[keep])

    pooled = group(np.ones(len(n), bool))
    local = np.array([group(np.arange(len(n)) == i) for i in range(len(n))])
    other = np.array([group(np.arange(len(n)) != i) for i in range(len(n))])
    y = test[..., 0]
    q = test[..., 1:]
    width = np.maximum(q[..., 11] - q[..., 1], 0.01 * s)
    keep = np.isfinite(y)
    assert keep.sum() == (1924 if kind == "trust" else 21240)

    def scale(offsets):
        return np.maximum(0, q[..., 6, None] + offsets * width[..., None])

    forecasts = {
        "original": q,
        "local": scale(local),
        "pooled": scale(pooled),
        "others": scale(other),
    }
    # Apply the same transform to all three comparisons. Floor at zero.
    results = {}
    for key, v in forecasts.items():
        scores = np.full(y.shape, np.nan)
        scores[keep] = crps13(y[keep], v[keep])
        cov = np.where(keep, (v[..., 1] <= y) & (y <= v[..., 11]), np.nan)
        results[key] = dict(
            crps=100 * scores / s, coverage=100 * cov, width=100 * (v[..., 11] - v[..., 1]) / s
        )
    paper = Path("results/papers/clinical_forecasting")
    model = "temperature" if arm == "temp" else "calendar"
    if kind == "site":
        ref = (
            pd.read_csv(paper / "analysis/site_peaks.csv")
            .set_index(["model", "method"])
            .loc[(model, "historical")]
        )
        baseline = [ref.crps, ref.coverage]
    else:
        tab = pd.read_csv(paper / "hierarchy/scores.csv").set_index(
            ["model", "arm", "method", "target"]
        )
        ref = tab.loc[
            ("chronos", "temperature" if arm == "temp" else "flag", "empirical", "daily_peak")
        ]
        baseline = [ref.crps, ref.coverage80]
    np.testing.assert_allclose(
        [np.nanmean(results["original"][key], axis=0).mean() for key in ["crps", "coverage"]],
        baseline,
        atol=1.0e-7,
    )
    table = []
    for block in (7, 14, 28):
        size = int(np.ceil(len(y) / block))
        counts = np.random.default_rng(SEED).multinomial(size, np.full(size, 1 / size), DRAWS)[
            :, np.arange(len(y)) // block
        ]
        den = counts @ keep
        good = (den > 0).all(axis=1)

        def summary(x, counts=counts, good=good, den=den):
            assert np.array_equal(np.isfinite(x), keep)
            vals = np.nanmean(x, axis=0)
            est = vals.mean()
            sim = (counts[good] @ np.nan_to_num(x) / den[good]).mean(axis=1)
            lo, hi = np.quantile(sim, [0.025, 0.975])
            return est, lo, hi, (vals < 0).sum()

        for key, ref in [
            ("local", "original"),
            ("pooled", "original"),
            ("others", "original"),
            ("pooled", "local"),
            ("others", "local"),
        ]:
            for metric in results[key]:
                u, v = results[key][metric], results[ref][metric]
                est, lo, hi, lower = summary(u - v)
                table.append(
                    dict(
                        target=kind,
                        inputs=arm,
                        metric=metric,
                        block=block,
                        model=key,
                        reference=ref,
                        estimate=np.nanmean(u, axis=0).mean(),
                        base=np.nanmean(v, axis=0).mean(),
                        change=est,
                        lo=lo,
                        hi=hi,
                        lower=lower,
                        units=len(n),
                        training_days=n.sum(),
                        test_days=keep.sum(),
                        dates=keep.any(axis=1).sum(),
                        draws=good.sum(),
                    )
                )
    out = pd.DataFrame(table)
    print(
        out.query("block == 14 and metric != 'width'").round(4).to_string(index=False), flush=True
    )
    return out


if __name__ == "__main__":
    a, r = load_panel()
    rows = [
        study(kind, arm, a, r.sort_values("j"))
        for kind in ("site", "trust")
        for arm in ("temp", "flag")
    ]
    pd.concat(rows, ignore_index=True).to_csv(HERE / "peak_calibration.csv", index=False)

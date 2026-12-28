"""Chronological checks for calibrated daily maxima. Run from repository root."""

# ruff: noqa: E402
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DEP = HERE.parent / "dependence"
sys.path.insert(0, str(DEP))
import simulate as S
from evaluate import METRICS, scores
from simulate import PAPER, SEED, TAU, R, np, pd

sys.path.insert(0, str(PAPER / "proximity"))
# Avoid importing the unrelated coverage.py project script through Numba.
sys.modules.setdefault("coverage", None)
from calibration import optimise


def dataset(period):
    """Same 28-day ranks as in the main analysis. Form features from forecast profiles."""
    test = period == "test"
    f = np.load(DEP / f"{period}_peak_forecasts.npz")
    d = {k: f[k] for k in ("case", "day", "site", "peak", "scale")}
    df, _, q = S.DATA[test]
    assert np.array_equal(d["site"], df.loc[d["case"]].j.to_numpy())
    assert np.array_equal(d["day"], df.loc[d["case"]].daynum.to_numpy())
    d["date"] = df.loc[d["case"]].day.to_numpy()
    d["issue"] = df.loc[d["case"]].issue.to_numpy()
    # At a single site reordering paths does not change half-hourly quantiles.
    for tail in ("flat", "normal"):
        d[tail] = f["q_historical_" + tail]
        v = np.empty((len(d["case"]), 3))
        for lo in range(0, len(v), 512):
            sl = slice(lo, lo + 512)
            z = np.maximum(0, q[d["case"][sl]].astype(float))
            resampled = S.interpolate(TAU, S.MID, S.margins(z)[tail])
            med = resampled[..., 6]
            v[sl] = np.column_stack(
                [med.max(1), med.mean(1), (resampled[..., 11] - resampled[..., 1]).mean(1)]
            )
        d["shape_" + tail] = v
    return d


def early_scale(data):
    """Avoid using later imports for scaling in the December 2024 holdout."""
    with np.load(R / "panel.npz") as f:
        day = f["day"].astype("datetime64[ns]")
        ix = (day >= np.datetime64("2023-06-01")) & (day < np.datetime64("2024-11-30"))
        scale = np.nanmean(f["y"][ix].astype(float), axis=0)
    assert np.isfinite(scale).all() and (scale > 0).all()
    S.SCALE = scale
    a = data.copy()
    a["scale"] = scale[a["site"]]
    for tail in ("flat", "normal"):
        a[tail] = a[tail].copy()
    for j in range(77):
        sub = S.sample(j, False)
        ids = np.searchsorted(a["case"], sub["case"])
        np.testing.assert_array_equal(a["case"][ids], sub["case"])
        m = S.margins(sub["q"])
        for tail in ("flat", "normal"):
            a[tail][ids] = S.peak(np.take_along_axis(m[tail], sub["order"], axis=-1))
    print(
        "Earlier peak rows with distinct quantiles under prior scale",
        np.any(data["flat"] != a["flat"], axis=1).sum(),
        flush=True,
    )
    return a


def select(d, ok):
    return {k: v[ok] for k, v in d.items()}


def features(d, tail):
    q = d[tail]
    high, mean, halfwidth = d["shape_" + tail].T
    h = np.maximum(0.01 * d["scale"], q[:, 11] - q[:, 1])
    return h, np.column_stack(
        [
            np.log(h / d["scale"]),
            (q[:, 6] - high) / h,
            halfwidth / h,
            (high - mean) / h,
            (q[:, 11] + q[:, 1] - 2 * q[:, 6]) / h,
        ]
    )


def predict(train, test, tail):
    q = train[tail]
    site = train["site"]
    idx = test["site"]
    qt = test[tail]
    n = np.bincount(site)
    assert (n > 0).all() and len(n) == 77
    h, x = features(train, tail)
    ht, xt = features(test, tail)
    mu, sd = x.mean(0), x.std(0)
    eye = np.eye(len(n)) * np.sqrt(len(n))

    def design(arr, j):
        return np.column_stack([eye[j], np.clip((arr - mu) / sd, -5, 5)])

    fit = design(x, site)
    design_t = design(xt, idx)
    w = 1 / (n[site] * train["scale"] * len(n))
    y = train["peak"]
    assert np.isfinite(fit).all() and np.isfinite(design_t).all()
    # Include the exact independently estimated site intercepts from the archive.
    local = np.zeros((len(idx), 2))
    for j in range(len(n)):
        ok = site == j
        weights = 1 / (n[j] * train["scale"][ok])
        b = optimise(np.ones((ok.sum(), 1)), (y[ok, None], q[ok, None, :], h[ok, None], weights))
        local[idx == j] = b.ravel()
    shared = optimise(fit, (y[:, None], q[:, None, :], h[:, None], w))

    def adjust(u):
        m = qt[:, 6, None]
        return np.maximum(
            0, m + ht[:, None] * u[:, 0, None] + np.clip(1 + u[:, 1, None], 0.2, 3) * (qt - m)
        )

    return {
        tail + "_raw": qt,
        tail + "_local": adjust(local),
        tail + "_shared": adjust(design_t @ shared.T),
    }


def analyse(train, test, name, start, length):
    assert train["date"].max() + np.timedelta64(1, "D") <= test["issue"].min()
    assert train["date"].max() + np.timedelta64(2, "D") <= test["date"].min()
    d = (test["date"] - np.datetime64(start)).astype("timedelta64[D]").astype(int)
    assert d.min() >= 0 and d.max() < length
    preds = {k: q for tail in ("flat", "normal") for k, q in predict(train, test, tail).items()}
    np.savez(
        HERE / f"{name}_peak_forecasts.npz",
        levels=TAU,
        **{k: test[k] for k in ("site", "case", "peak", "date", "scale")},
        **{"q_" + k: v for k, v in preds.items()},
    )
    score = {k: scores(v, test["peak"], test["scale"])[0] for k, v in preds.items()}
    y = np.stack(list(score.values()), axis=1)
    n = np.bincount(train["site"])
    counts = np.bincount(test["site"])
    site = test["site"]
    raw = np.zeros((77, *y.shape[1:]))
    np.add.at(raw, site, y)
    individual = raw / counts[:, None, None]
    point = individual.mean(0)
    names = list(preds)
    print(name, pd.DataFrame(point, index=names, columns=METRICS).round(4).to_string(), flush=True)
    pairs = [(k, "flat_raw") for k in names if k != "flat_raw"] + [
        ("normal_shared", "normal_raw"),
        ("flat_shared", "flat_local"),
        ("normal_shared", "normal_local"),
        ("normal_shared", "flat_shared"),
        ("normal_local", "normal_raw"),
        ("normal_local", "flat_local"),
    ]
    meta = dict(
        period=name,
        training=len(train["date"]),
        cases=len(d),
        sites=len(n),
        dates=len(np.unique(d)),
        first_fit=train["date"].min(),
        last_fit=train["date"].max(),
        first_score=test["date"].min(),
        last_score=test["date"].max(),
        min_fit=n.min(),
    )
    rows = []
    for block in (7, 14, 28):
        count = int(np.ceil(length / block))
        code = (d // block) * 77 + site
        sums = np.zeros((count * 77, np.prod(y.shape[1:])))
        np.add.at(sums, code, y.reshape(len(d), -1))
        bins = np.bincount(code, minlength=count * 77).reshape(count, 77)
        draws = np.random.default_rng(SEED).multinomial(count, np.full(count, 1 / count), 3999)
        den = draws @ bins
        ok = (den > 0).all(1)
        w = (draws[ok, :, None] / den[ok, None, :] / 77).reshape(ok.sum(), -1)
        boot = (w @ sums).reshape(ok.sum(), *y.shape[1:])
        for model, ref in pairs:
            i, j = names.index(model), names.index(ref)
            change = individual[:, i] - individual[:, j]
            dist = boot[:, i] - boot[:, j]
            lo, hi = np.quantile(dist, [0.025, 0.975], axis=0)
            for k, metric in enumerate(METRICS):
                x = change[:, k]
                row = dict(
                    **meta,
                    block=block,
                    draws=ok.sum(),
                    model=model,
                    reference=ref,
                    metric=metric,
                    estimate=point[i, k],
                    base=point[j, k],
                    change=x.mean(),
                    lo=lo[k],
                    hi=hi[k],
                    sites_lower=(x < 0).sum(),
                    sites_28=(n >= 28).sum(),
                    change_at_least_28=x[n >= 28].mean(),
                )
                rows.append(row)
    result = pd.DataFrame(rows)
    print(
        result.query('block==14 and metric=="crps"')[
            ["model", "reference", "change", "lo", "hi", "sites_lower", "change_at_least_28"]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )
    return result


def main():
    S.DATA.update({test: S.archive(test) for test in (False, True)})
    train = dataset("earlier")
    test = dataset("test")
    reference = analyse(train, test, "test", "2025-06-01", 342)
    archived = pd.read_csv(PAPER / "proximity/conditional_peaks.csv").query(
        'target=="site" and inputs=="temp" and reference=="original"'
    )
    for key, source in [("flat_shared", "shared_slopes"), ("flat_local", "constant_local")]:
        for metric in ["crps", "coverage", "width"]:
            a = archived[(archived.model == source) & (archived.metric == metric)].sort_values(
                "block"
            )
            b = reference[
                (reference.model == key)
                & (reference.metric == metric)
                & (reference.reference == "flat_raw")
            ].sort_values("block")
            cols = ["estimate", "base", "change", "lo", "hi"]
            np.testing.assert_allclose(a[cols], b[cols], atol=1e-7, rtol=0)
    print("90 calibration estimates and limits reproduced to 1e-7", flush=True)
    earlier = early_scale(train)
    fit = select(earlier, earlier["date"] <= np.datetime64("2024-11-29"))
    future = select(earlier, earlier["date"] >= np.datetime64("2024-12-01"))
    checks = analyse(fit, future, "early_holdout", "2024-12-01", 181)
    pd.concat([reference, checks], ignore_index=True).to_csv(
        HERE / "comparisons.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    main()

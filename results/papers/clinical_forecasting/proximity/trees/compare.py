"""One-day LightGBM comparison of recent anomalies from other sites.

Run this script from the source repository root using the project Python.
Only aggregate results and training diagnostics are saved.
"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path("code/scripts/hospital_forecast_v2").resolve()))
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import trees as T  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402
from score import Panel, crps13  # noqa: E402

HERE = Path(__file__).resolve().parent
SEED = 413


def anomalies(a):
    """Departure at each observed half-hour from the past four comparable weeks."""
    y = a["y"].astype(float)
    ref = np.full((4, *y.shape), np.nan, dtype="float32")
    for week in range(1, 5):
        ref[week - 1, week * 336 :] = y[: -week * 336]
    count = np.isfinite(ref).sum(0)
    mean = np.nansum(ref, axis=0) / np.maximum(count, 1)
    delta = np.where(count >= 2, y - mean, np.nan)
    ok = np.isfinite(delta)
    c = np.vstack([np.zeros((1, y.shape[1])), np.cumsum(ok, axis=0)])
    diff = np.vstack([np.zeros((1, y.shape[1])), np.nancumsum(delta, axis=0)])
    base = np.vstack([np.zeros((1, y.shape[1])), np.cumsum(np.where(ok, mean, 0), axis=0)])
    ends = np.arange(32, len(y), 48) + 1
    assert np.all(a["slot"][ends - 1] == 32)
    series = []
    for width in [12, 48, 336]:
        begin = np.maximum(0, ends - width)
        n = c[ends] - c[begin]
        u = (diff[ends] - diff[begin]) / np.maximum(base[ends] - base[begin], 0.1 * n + 1e-10)
        series.append(np.where(n >= np.ceil(width * 0.75), np.clip(u, -2, 2), np.nan))
    return np.stack(series, axis=-1)


def transfer(a, r, c):
    """Match donors in space, or by earlier correlation of 24 h deviations."""
    assert np.array_equal(r.j, np.arange(len(r)))
    g = pd.read_parquet(
        "code/data/geo/sites_geo.parquet", columns=["site_code", "eastings", "northings"]
    )
    xy = g.set_index("site_code", verify_integrity=True).loc[r.site].to_numpy(float)
    assert np.isfinite(xy).all()
    u = np.sqrt(3) * cdist(xy, xy) / 60000
    geo = (1 + u) * np.exp(-u)
    fields = anomalies(a)
    outputs = {
        k: np.full_like(fields, np.nan) for k in ("all", "geography", "covariance", "permuted")
    }
    perm = np.random.default_rng(SEED).permutation(len(r))
    days = c["last"].to_numpy() // 48
    assert np.all(days * 48 + 32 == c["last"].to_numpy())
    assert np.all(c["first"] - c["last"] == 16)
    # Fit the peer covariance at 28-day intervals with a seven-day gap.
    # No covariance is fitted using observations from validation or test.
    first = days.min()
    final = days[c.split.eq("train")].max()
    previous = None
    for d in np.unique(days):
        origin = min(d, final)
        stop = first + 28 * ((origin - first) // 28) - 7
        assert stop + 7 <= d and stop < final
        if previous != stop:
            vals = fields[max(0, stop - 365) : stop, :, 1].copy()
            mask = np.isfinite(vals)
            center = np.nansum(vals, axis=0) / np.maximum(1, mask.sum(0))
            z = np.where(mask, vals - center, 0)
            z = z / np.maximum(np.linalg.norm(z, axis=0), 1e-7)
            corr = z.T @ z
            np.fill_diagonal(corr, 1.0)
            previous = stop
        available = np.isfinite(fields[d]).all(axis=1)
        assert available.sum() >= 9
        weight = available[None, :] & ~np.eye(len(r), dtype=bool)
        outputs["all"][d] = (weight / weight.sum(1, keepdims=True)) @ np.nan_to_num(fields[d])
        for name, cov in [
            ("geography", geo),
            ("covariance", corr),
            ("permuted", geo[np.ix_(perm, perm)]),
        ]:
            donor = np.argsort(np.where(weight, -cov, np.inf), axis=1, kind="stable")[:, :8]
            target = np.arange(len(r))[:, None]
            assert weight[target, donor].all() and (target != donor).all()
            K = cov[donor[:, :, None], donor[:, None, :]] + 0.35 * np.eye(8)
            w = np.linalg.solve(K, cov[target, donor, None])[..., 0]
            outputs[name][d] = np.einsum("nk,nkf->nf", w, fields[d, donor])
    outputs["own"] = fields
    return {k: x[days, c.j.to_numpy()].astype("float32") for k, x in outputs.items()}


def build():
    a, r = T.load_panel()
    cases = T.load_cases(1)
    pos = np.flatnonzero(cases.eligible & cases.split.isin(["train", "validation", "test"]))
    c = cases.iloc[pos].reset_index(drop=True)
    test = c.split.eq("test").to_numpy()
    panel = Panel(c[test].reset_index(drop=True), a, r)
    assert len(panel.y) == 1199016
    m = transfer(a, r.sort_values("j"), c)
    print("Donor fields available", {k: np.isfinite(v).mean() for k, v in m.items()}, flush=True)
    base, L, y = T.Features(a, 1).build(c, chunk=3200)
    temp = T.temperature_features(cases, pos, c, "issued", 1)
    X = np.column_stack([base, temp, np.repeat(m.pop("own"), 48, axis=0)])
    del base, temp
    good = np.isfinite(y)
    train = np.repeat((c.split.eq("train") & c.usable).to_numpy(), 48) & good
    val = np.repeat((c.split.eq("validation") & c.usable).to_numpy(), 48) & good
    # Draw once and share across all models and quantiles. Each six-hour
    # interval of each training case with at least one observation contributes.
    rnd = np.random.default_rng(SEED).random(len(train), dtype="float32")
    pick = (
        np.where(train, rnd, -1.0).reshape(-1, 12).argmax(axis=1) + np.arange(len(train) // 12) * 12
    )
    pick = pick[train[pick]]
    inds = [pick, np.flatnonzero(val), np.flatnonzero(np.repeat(test, 48))]
    assert np.array_equal(np.unique(pick // 48), np.flatnonzero(train.reshape(-1, 48).any(1)))
    print(
        "rows",
        train.sum(),
        len(pick),
        val.sum(),
        "training site-days",
        len(np.unique(pick // 48)),
        flush=True,
    )
    return X, m, L[test], y, inds, panel


def run(X, m, L, y, inds, panel):
    params = dict(
        T.PARAMS,
        num_leaves=31,
        learning_rate=0.075,
        max_bin=127,
        num_threads=1,
        feature_fraction=1.0,
        force_row_wise=False,
        force_col_wise=True,
    )
    summary = []
    losses = {}
    for name in ["own", "geography", "covariance", "all", "permuted", "joint"]:
        start = time.monotonic()
        extra = (
            []
            if name == "own"
            else [m["geography"], m["covariance"]]
            if name == "joint"
            else [m[name]]
        )
        tr, va, te = [np.column_stack([X[i]] + [v[i // 48] for v in extra]) for i in inds]

        def fit(alpha, tr=tr, va=va, te=te):
            a = lgb.Dataset(tr, label=y[inds[0]], free_raw_data=True)
            b = lgb.Dataset(va, label=y[inds[1]], reference=a, free_raw_data=True)
            model = lgb.train(
                {**params, "alpha": float(alpha)},
                a,
                num_boost_round=200,
                valid_sets=[b],
                callbacks=[lgb.early_stopping(25, verbose=False)],
            )
            return model.predict(te, num_threads=1), int(model.best_iteration)

        with ThreadPoolExecutor(max_workers=7) as workers:
            fits = list(workers.map(fit, T.QUANTILES))
        raw = np.column_stack([p[0] for p in fits])
        pred = T.finish(raw, L)
        assert np.isfinite(pred).all() and np.all(np.diff(pred, axis=2) >= 0)
        losses[name] = crps13(panel.y, pred[panel.mask])
        details = dict(
            model=name,
            n_features=tr.shape[1],
            train_rows=len(tr),
            validation_rows=len(va),
            test_rows=len(panel.y),
            sites=len(panel.sites),
            days=len(np.unique(panel.day)),
            crps=panel.scaled(losses[name]),
        )
        for prob, (_, best) in zip(T.QUANTILES, fits, strict=True):
            details[f"trees_{prob:g}"] = best
        summary.append(details)
        print(name, details, "elapsed", round(time.monotonic() - start, 1), flush=True)
        pd.DataFrame(summary).to_csv(HERE / "scores.csv", index=False)
        comparisons = []
        for arm in list(losses)[1:]:
            for ref in ("own", "all", "permuted", "geography", "covariance"):
                if ref not in losses or arm == ref:
                    continue
                if arm in ("all", "permuted") and ref != "own":
                    continue
                if arm == "geography" and ref == "covariance":
                    continue
                est = panel.paired(losses[arm], losses[ref])
                assert (
                    abs(panel.scaled(losses[arm]) - panel.scaled(losses[ref]) - est["change"])
                    < 1e-9
                )
                comparisons.append(dict(model=arm, reference=ref, **est))
        if comparisons:
            table = pd.DataFrame(comparisons)
            table.to_csv(HERE / "contrasts.csv", index=False)
            print(table.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run(*build())

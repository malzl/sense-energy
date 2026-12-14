"""One-day LightGBM comparison of four-neighbour profiles.

Fit the conditional median on the training sample. For each of the 48
half-hours, add seven quantiles of validation residuals pooled over sites.
Both median predictions and residuals use the normalised import scale.

Run this script from the source repository root using the project Python.
Only aggregate results and training diagnostics are saved.
"""

import os
import sys
import time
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
from score import Panel, crps13  # noqa: E402
from sklearn.metrics.pairwise import haversine_distances  # noqa: E402

HERE = Path(__file__).resolve().parent
SEED = 413


def networks(r):
    """Construct the two sets of four neighbours, with no self-links."""
    assert np.array_equal(r.j, np.arange(len(r)))
    g = pd.read_parquet(
        "code/data/geo/sites_geo.parquet", columns=["site_code", "latitude", "longitude"]
    )
    coords = g.set_index("site_code", verify_integrity=True).loc[r.site].to_numpy(float)
    assert np.isfinite(coords).all()
    dist = haversine_distances(np.radians(coords))
    np.fill_diagonal(dist, np.inf)
    near = np.argsort(dist, axis=1, kind="stable")[:, :4]
    graph = np.zeros_like(dist)
    np.put_along_axis(graph, near, 1.0, axis=1)
    perm = np.random.default_rng(SEED).permutation(len(r))
    matrices = {"geography": graph, "permuted": graph[np.ix_(perm, perm)]}
    for graph in matrices.values():
        assert not graph.diagonal().any() and np.all(graph.sum(1) == 4)
    return dist, matrices


def transfer(a, r, c):
    """The four historical spatial predictors, applied at 16:30 local time."""
    _, matrices = networks(r)
    last = c["last"].to_numpy()
    assert np.all(last % 48 == 32) and np.all(c["first"] - last == 16) and last.min() >= 671
    result = {name: np.zeros((len(c), 4), dtype=np.float32) for name in ("own", *matrices)}
    for t, idx in c.groupby("last", sort=False).indices.items():
        past = a["hist"][t - 335 : t + 1].astype(float)
        week = a["hist"][t - 671 : t - 335].astype(float)
        y = a["y"][t - 335 : t + 1]
        scale = np.maximum(past.mean(0), 0.1)
        fields = (
            np.column_stack(
                [
                    past[-1],
                    past[-12:].mean(0),
                    (past[-48:] - week[-48:]).mean(0),
                    (past[-12:] - week[-12:]).mean(0),
                ]
            )
            / scale[:, None]
        )
        eligible = (np.isfinite(y).sum(0) >= 269) & np.isfinite(y[-48:]).any(0)
        j = c.j.to_numpy()[idx]
        assert eligible[j].all() and np.isfinite(fields).all()
        result["own"][idx] = fields[j]
        for name, mat in matrices.items():
            w = mat[j] * eligible[None, :]
            count = w.sum(1)[:, None]
            result[name][idx] = np.divide(
                w @ fields, count, out=np.full((len(j), 4), np.nan), where=count > 0
            )
    return result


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
        num_threads=2,
        feature_fraction=1.0,
        force_row_wise=False,
        force_col_wise=True,
    )
    summary = []
    losses = {}
    for name in ["own", "geography", "permuted"]:
        start = time.monotonic()
        extra = [] if name == "own" else [m[name]]
        tr, va, te = [np.column_stack([X[i]] + [v[i // 48] for v in extra]) for i in inds]

        a = lgb.Dataset(tr, label=y[inds[0]], free_raw_data=True)
        b = lgb.Dataset(va, label=y[inds[1]], reference=a, free_raw_data=True)
        model = lgb.train(
            {**params, "alpha": 0.5},
            a,
            num_boost_round=200,
            valid_sets=[b],
            callbacks=[lgb.early_stopping(25, verbose=False)],
        )
        # All three models use the same validation rows. Row position modulo
        # 48 gives the target half-hour before any missing readings are removed.
        residual = y[inds[1]] - model.predict(va, num_threads=2)
        offsets = np.stack(
            [np.quantile(residual[inds[1] % 48 == slot], T.QUANTILES) for slot in range(48)]
        )
        raw = model.predict(te, num_threads=2)[:, None] + offsets[inds[2] % 48]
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
        details["trees_median"] = int(model.best_iteration)
        summary.append(details)
        print(name, details, "elapsed", round(time.monotonic() - start, 1), flush=True)
        pd.DataFrame(summary).to_csv(HERE / "scores.csv", index=False)
        comparisons = []
        for arm in list(losses)[1:]:
            for ref in ("own", "permuted"):
                if ref not in losses or arm == ref:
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

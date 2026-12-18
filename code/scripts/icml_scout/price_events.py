"""M5 first large price drops, conditional on the published event-week price.

Run on CPU with the pinned local Parquet file. Only aggregate scores are written.
"""

import hashlib
import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / "results/experiments/icml_scout/transfer"
REV = "d3e7e720f4158eab03ebcb021f1cce779cd92acc"
CACHE = Path.home() / ".cache/huggingface/hub/datasets--autogluon--fev_datasets/snapshots"
SOURCE = Path(os.environ.get("FEV_DATA", CACHE / REV)) / "m5/1D/train-00000-of-00001.parquet"
SHA = "69fc4c0eba0003780a2ccb64bcf9b1b93764c36ae6853901c98dd5dd6b984599"
SPLIT = pd.Timestamp("2014-01-01")
WEEK = timedelta(days=7)


def events():
    """Keep only the first recorded drop of at least 10% in each item-store series."""
    with SOURCE.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    columns = ["timestamp", "sell_price", "target", "item_id", "store_id", "dept_id"]
    rows = []
    counts = np.zeros(4, dtype=int)
    for batch in pq.ParquetFile(SOURCE).iter_batches(batch_size=512, columns=columns):
        for r in batch.to_pandas().itertuples(index=False):
            p = np.rint(100 * r.sell_price).astype(int)
            cuts = np.flatnonzero(10 * p[1:] <= 9 * p[:-1]) + 1
            counts += [1, len(p), len(cuts), int(bool(len(cuts)))]
            if not len(cuts):
                continue
            t = cuts[0]
            if t < 56 or t + 7 > len(p):
                continue
            past = r.target[t - 56 : t].astype(float)
            if (past > 0).sum() < 8:
                continue
            day = pd.Timestamp(r.timestamp[t])
            assert day.dayofweek == 5 and (p[t : t + 7] == p[t]).all()
            assert (np.diff(r.timestamp[t - 56 : t + 7]) == np.timedelta64(1, "D")).all()
            local = past.reshape(8, 7).sum(1)
            scale = local.mean()
            rows.append(
                dict(
                    item=r.item_id,
                    store=r.store_id,
                    dept=r.dept_id,
                    day=day,
                    price=p[t] / 100,
                    drop=1 - p[t] / p[t - 1],
                    relative_price=p[t] / p[t - 56 : t].mean(),
                    active=(past > 0).mean(),
                    scale=scale,
                    local=local / scale,
                    y=float(r.target[t : t + 7].sum()) / scale,
                )
            )
    d = pd.DataFrame(rows).sort_values("day", kind="stable", ignore_index=True)
    assert counts.tolist() == [30490, 47649940, 17041, 9263]
    assert len(d) == 5459 and not d.duplicated(["item", "store"]).any()
    return d


def crps(values, y, weights=None):
    """Exact CRPS of a discrete distribution, in percent of the prior weekly mean."""
    order = np.argsort(values)
    z = np.asarray(values)[order]
    w = np.full(len(z), 1 / len(z)) if weights is None else weights[order]
    assert np.isclose(w.sum(), 1) and (w >= 0).all()
    return 100 * (w @ (np.abs(z - y) - (2 * np.cumsum(w) - w - 1) * z))


def equal_size(values, y, k, pooled):
    """Expected empirical CRPS of k distinct uniform draws from the full donor pool."""
    n = len(values)
    assert 1 <= k <= n and n > 1
    mae = 100 * np.mean(np.abs(values - y))
    # Each off-diagonal pair has the population separation conditional on distinct draws.
    return mae - ((k - 1) / k) * (n / (n - 1)) * (mae - pooled)


def history(d):
    """Construct same-item donor sets and response features as of each origin."""
    items = d.item.to_numpy()
    stores = d.store.to_numpy()
    y = d.y.to_numpy()
    prices = d["drop"].to_numpy()
    first = d.day.searchsorted(d.day).astype(int)
    peers, features = [], []
    for i, stop in enumerate(first):
        js = np.flatnonzero(items[:stop] == items[i])
        peers.append(js)
        if not len(js):
            features.append([0, 0, 1, 1, 1, 0, 0])
            continue
        assert (stores[js] != stores[i]).all() and d.day.iloc[js[-1]] + WEEK <= d.day.iloc[i]
        _, n = np.unique(d.day.to_numpy()[js], return_counts=True)
        means = np.add.reduceat(y[js], np.r_[0, n.cumsum()[:-1]]) / n
        features.append(
            [
                len(js),
                len(n),
                means.mean(),
                means[-1],
                np.median(y[js]),
                prices[js].mean() - prices[i],
                (d.day.iloc[i] - d.day.iloc[js[-1]]).days,
            ]
        )
    return peers, np.asarray(features), first


def forest(d, ix, peer_features):
    """Empirical distributions weighted by shared leaves in a monthly expanding forest."""
    local = np.stack(d.local)
    theta = 2 * np.pi * d.day.dt.dayofyear.to_numpy() / 365.25
    x = np.column_stack(
        [
            d[["price", "drop", "relative_price", "active", "scale"]],
            local,
            local[:, -2:].mean(1),
            local[:, -4:].mean(1),
            local.std(1),
            np.sin(theta),
            np.cos(theta),
            d.day.dt.year,
            pd.get_dummies(d[["store", "dept"]], dtype=float),
        ]
    )
    y = d.y.to_numpy()
    out = pd.DataFrame(index=ix, columns=["forest", "forest_peers"], dtype=float)
    for _, queries in d.loc[ix].groupby(d.day.dt.to_period("M")):
        test = queries.index.to_numpy()
        stop = d.day.searchsorted(queries.day.min() - WEEK, side="right")
        assert (d.day.iloc[:stop] + WEEK <= queries.day.min()).all()
        for name, design in [("forest", x), ("forest_peers", np.column_stack([x, peer_features]))]:
            model = ExtraTreesRegressor(
                n_estimators=64, min_samples_leaf=15, max_features=0.7, n_jobs=1, random_state=701
            )
            model.fit(design[:stop], np.log1p(y[:stop]))
            enc = OneHotEncoder()
            leaves = enc.fit_transform(model.apply(design[:stop]))
            query = enc.transform(model.apply(design[test]))
            weights = query.multiply(1 / np.asarray(leaves.sum(axis=0))) @ leaves.T
            for i, w in zip(test, weights.toarray() / model.n_estimators, strict=True):
                out.loc[i, name] = crps(y[:stop], y[i], w)
    return out


def controls(z, groups, y, balanced):
    """Expected losses over all donor selections. No outcome-dependent choice of pairs."""
    _, g, n = np.unique(groups, return_inverse=True, return_counts=True)
    repeated = n >= 2
    if not repeated.any() or len(n) < 2 or (balanced and repeated.sum() < 2):
        return None
    # Uniform anchor date among repeated dates, then uniform store within that date.
    # In the balanced subset both dates must have at least two donors.
    anchor = repeated[g] / n[g] / repeated.sum()
    available = repeated if balanced else np.ones(len(n), dtype=bool)
    same = (g[:, None] == g) & ~np.eye(len(z), dtype=bool)
    within = same / np.maximum(1, n[g, None] - 1)
    across = ((g[:, None] != g) * available[g]) / n[g] / (available.sum() - 1)
    assert np.allclose(anchor @ within, anchor)
    if balanced:
        assert np.allclose(anchor @ across, anchor)
    # CRPS of two equally weighted atoms.
    one = 100 * np.abs(z - y)
    pair = (one[:, None] + one) / 2 - 25 * np.abs(z[:, None] - z)
    return {
        "one_store": anchor @ one,
        "two_same_date": anchor @ (within * pair).sum(1),
        "two_dates": anchor @ (across * pair).sum(1),
    }


def compare(d):
    peers, features, first = history(d)
    eligible = features[:, 0] > 0
    ix = np.flatnonzero(eligible & (d.day >= SPLIT))
    assert eligible.sum() == 2993 and len(ix) == 1376
    assert d.item.iloc[ix].nunique() == 712 and d.day.iloc[ix].nunique() == 126
    loss = forest(d, ix, features)
    dates, items, y = d.day.to_numpy(), d.item.to_numpy(), d.y.to_numpy()
    local = np.stack(d.local)
    center = local[:, -2:].mean(1)
    pairs = {False: {}, True: {}}
    for i in ix:
        js = peers[i]
        z = y[js]
        unrelated = y[: first[i]][items[: first[i]] != items[i]]
        _, group, counts = np.unique(dates[js], return_inverse=True, return_counts=True)
        w = 1 / counts[group] / len(counts)
        loss.loc[i, "local"] = crps(local[i], y[i])
        pooled = crps(unrelated, y[i])
        loss.loc[i, "unrelated"] = pooled
        loss.loc[i, "unrelated_k"] = equal_size(unrelated, y[i], len(js), pooled)
        loss.loc[i, "same_item"] = crps(z, y[i])
        loss.loc[i, "equal_dates"] = crps(z, y[i], w)
        aligned = np.maximum(0, center[i] + z - center[js])
        loss.loc[i, "residual"] = crps(aligned, y[i])
        for balanced, scores in pairs.items():
            trial = controls(z, dates[js], y[i], balanced)
            if trial:
                scores[i] = trial
    assert len(pairs[False]) == 224 and len(pairs[True]) == 46
    yield "test", loss, ["local", "forest", "unrelated", "same_item", "unrelated_k"]
    for balanced, scores in pairs.items():
        name = "balanced_dates" if balanced else "paired_dates"
        yield name, pd.DataFrame.from_dict(scores, orient="index"), ["one_store", "two_same_date"]


def report(d, sample, loss, refs):
    """Equal item weighting, with paired product and four-week block multipliers."""
    cases = d.loc[loss.index]
    products, item, counts = np.unique(cases.item, return_inverse=True, return_counts=True)
    weeks = (cases.day - SPLIT).dt.days // 28
    blocks, block = np.unique(weeks, return_inverse=True)
    rng = np.random.default_rng(18031)
    draws = rng.exponential(size=(2000, len(products)))[:, item]
    draws *= rng.exponential(size=(2000, len(blocks)))[:, block]
    weights = np.vstack([np.ones(len(cases)), draws]) / counts[item]
    weights /= weights.sum(1, keepdims=True)
    scores = weights @ loss.to_numpy()
    assert np.isfinite(scores).all() and (scores > 0).all()
    for ref in refs:
        for col, model in enumerate(loss.columns):
            if model == ref:
                continue
            gain = 100 * (1 - scores[:, col] / scores[:, loss.columns.get_loc(ref)])
            lo, hi = np.quantile(gain[1:], [0.025, 0.975])
            yield dict(
                sample=sample,
                cases=len(cases),
                items=len(products),
                dates=cases.day.nunique(),
                blocks=len(blocks),
                model=model,
                crps=scores[0, col],
                reference=ref,
                gain=gain[0],
                lo=lo,
                hi=hi,
            )


if __name__ == "__main__":
    data = events()
    rows = [r for part in compare(data) for r in report(data, *part)]
    table = pd.DataFrame(rows)
    DEST.mkdir(parents=True, exist_ok=True)
    table.to_csv(DEST / "m5_prices.csv", index=False, float_format="%.8f")
    print(table.round(3).to_string(index=False))

"""Read the cached public and SENSE data and form simultaneous aggregation problems.
The aggregate coordinates follow the leaves. No base predictions or case-level data are saved.
"""

import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from learn import HERE

sys.path.insert(0, str(HERE.parents[1] / "pfn"))
from groups import SOURCE, _predict
from hospital import V2, read, windows


def memberships(keys):
    return np.array([[float(k == g) for k in keys] for g in sorted(set(keys))])


def mapping(m):
    # Observations ordered by site first, time of day second.
    return np.vstack(
        [np.kron(np.eye(m), np.ones((1, 7))), np.tile(np.eye(7), (1, m)), np.ones((1, m * 7))]
    )


def sense():
    sites, forecasts = read()
    trusts, ft = read(True)
    with np.load(V2 / "panel.npz") as data:
        raw = data["y"]
    obs = raw[
        sites["first"].to_numpy()[:, None] + np.arange(48), sites.j.to_numpy()[:, None]
    ].astype(float)
    blocks = obs.reshape(len(sites), 6, 8).sum(-1)
    days = sites[sites.clock_change].day
    sites = sites.loc[(sites.observed == 48) & ~sites.clock_change]
    loc = {(r.j, r.day): r.Index for r in sites.itertuples()}
    for j, g in trusts[~trusts.day.isin(days)].groupby("j"):
        g = g.sort_values("day")
        idx = windows(g)
        members = g.members.iloc[0]
        ids = np.array([[loc[k, r.day] for k in members] for r in g.itertuples()])
        m = len(members)
        G = np.vstack(
            [np.kron(np.eye(m), np.ones((1, 6))), np.tile(np.eye(6), (1, m)), np.ones((1, m * 6))]
        )
        x = forecasts[ids]
        f = np.c_[x[:, :, 1:].reshape(len(ids), -1), x[:, :, 0], ft[g.index, 1:], ft[g.index, 0]]
        y = blocks[ids].reshape(len(ids), -1)
        yield "SENSE", str(j), G, f[idx], y[idx], g.day.to_numpy()[idx[:, -1]]


def m5():
    # Right-align all items. A day before the first observation counts as zero.
    path = SOURCE / "m5/1D"
    vals = {}
    seen = set()
    seen_dates = []
    for f in path.glob("*.parquet"):
        p = pq.ParquetFile(f)
        for t in p.iter_batches(
            batch_size=512,
            columns=["id", "timestamp", "target", "dept_id", "store_id"],
            use_threads=False,
        ):
            ts = t["timestamp"]
            r = np.asarray(ts.offsets)
            v = np.asarray(ts.values).astype("datetime64[D]").astype(int)
            assert np.all((np.diff(v) == 1) | np.isin(np.arange(len(v) - 1), r[1:-1] - 1))
            end = v[r[1:] - 1]
            seen_dates.extend(end.tolist())
            u = t["target"]
            z = np.asarray(u.values)
            assert np.isfinite(z).all() and (z >= 0).all()
            np.testing.assert_array_equal(np.asarray(u.offsets), r)
            for i, (name, store, dept) in enumerate(
                zip(t["id"].to_pylist(), t["store_id"].to_pylist(), t["dept_id"].to_pylist())
            ):
                assert name not in seen
                seen.add(name)
                a = z[r[i] : r[i + 1]]
                vals.setdefault((store, dept), np.zeros(1969))[-len(a) :] += a
    assert len(set(seen_dates)) == 1 and len(vals) == 70 and len(seen) == 30490
    stores, depts = zip(*sorted(vals))
    y = np.stack([vals[k] for k in sorted(vals)], 1)
    G = np.vstack(
        [
            memberships(stores),
            memberships([s[:2] for s in stores]),
            memberships(depts),
            np.ones((1, 70)),
        ]
    )
    return G, y


def matrix(t, label="target"):
    series = []
    for v, z in zip(t["timestamp"].to_pylist(), t[label].to_pylist()):
        series.append(pd.Series(z, index=pd.DatetimeIndex(v)))
    d = pd.concat(series, axis=1, join="inner")
    assert d.index.is_monotonic_increasing and (
        len(np.unique(np.diff(d.index))) == 1
        or (d.index.to_period("Q").asi8[1:] - d.index.to_period("Q").asi8[:-1] == 1).all()
    )
    assert np.isfinite(d.values).all()
    return d.to_numpy(dtype=float)


def sources():
    for label in ("ercot", "hospital_admissions"):
        t = pq.read_table(SOURCE / label / "1D")
        day = matrix(t)
        x = (
            day[len(day) % 7 :]
            .reshape(-1, 7, day.shape[1])
            .transpose(0, 2, 1)
            .reshape(len(day) // 7, -1)
        )
        yield label, mapping(day.shape[1]), x, 52, 80, 32
    t = pq.read_table(SOURCE / "favorita_transactions/1D")
    fam = np.vstack([memberships(t["state"].to_pylist()), np.ones((1, len(t)))])
    yield "favorita", fam, matrix(t, "transactions"), 7, 280, 32
    t = pq.read_table(SOURCE / "hierarchical_sales/1W")
    fam = np.vstack(
        [memberships([s.split("_")[1] for s in t["id"].to_pylist()]), np.ones((1, len(t)))]
    )
    yield "sales", fam, matrix(t), 52, 90, 32
    G, y = m5()
    yield "m5", G, y, 7, 280, 32
    t = pq.read_table(SOURCE / "australian_tourism")
    x = matrix(t)
    keys = t["id"].to_pylist()
    G = np.vstack(
        [
            memberships([k.split(" - ")[1] for k in keys[33:]]),
            np.repeat(np.eye(28), 2, axis=1),
            np.ones((1, 56)),
        ]
    )
    # Match the order of the four purposes in the observed archive.
    G[:4] = G[[1, 3, 0, 2]]
    np.testing.assert_allclose(x[:, 33:] @ G.T, np.c_[x[:, 1:33], x[:, 0]], atol=1.0e-6)
    yield "tourism", G, x[:, 33:], 4, 16, 8


def public():
    for name, G, y, season, norig, n in sources():
        all_y = np.c_[y, y @ G.T]
        origins = np.arange(len(all_y) - norig - n, len(all_y))
        f = np.array([_predict(all_y[:t], season) for t in origins])
        idx = np.arange(norig)[:, None] + np.arange(n + 1)
        yield name, name, G, f[idx], y[origins][idx], origins[n:]


if __name__ == "__main__":
    for d in [public, sense]:
        for name, _, G, f, y, dates in d():
            print(name, G.shape, f.shape, y.shape, len(dates), flush=True)

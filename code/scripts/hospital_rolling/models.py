"""CPU rolling comparators and controlled incremental experiments."""

import time

import numpy as np
from features import design, prepare_inputs
from grid import END, H, P, load
from verify import evaluate

REFERENCES = [
    "latest",
    "lastweek",
    "climatology",
    "ewma",
    "sarima",
    "kde",
    "holidaykde",
    "lear",
    "tiny",
]
PLAIN = ["uni", "time", "calendar", "type", "estate"]
EXTERNAL = [
    "normal",
    "control",
    "deg",
    "solar",
    "net",
    "wind",
    "precip",
    "humidity",
    "lags",
    "ensemble",
    "ifs",
    "weather",
    "full",
    "traffic",
    "air",
    "pollen",
    "beds",
    "combined",
]
PEERS = [
    "near",
    "krige",
    "outside",
    "placebo",
    "peer",
    "province",
    "class",
    "trust",
    "pooled",
    "corr",
    "krigewx",
    "outsidewx",
    "placebowx",
]
HISTORY = [2, 6, 12, 0]
TRANSFER = [
    f"{axis}_{w}_{name}"
    for w in [0, 2, 6, 12]
    for axis in ["all", "site", "trust"]
    for name in ["control", "calendar"]
]
VISITS = ["visit", "visits", "stale"]
F = [0, 2, 6, 12, 24, 48, 96, 192, 288, 384]


def splitarm(key):
    if key.count("_") == 2:
        axis, w, arm = key.split("_")
        return arm, axis, int(w)
    return key, "", 0


def sample(a, first, last, n, seed):
    rng = np.random.default_rng(seed)
    t = rng.integers(first + H, last, size=n)
    j = rng.integers(len(a["scale"]), size=n)
    h = rng.integers(H, size=n)
    h[: n // 4] %= 48
    u = t - h
    valid = (a["clock"][u - 1] == a["clock"][t]) & a["ok"][u, j] & np.isfinite(a["y"][t, j])
    return u[valid], j[valid], t[valid]


def bins(a, u, j, t):
    return np.searchsorted(F, t - u, side="right") - 1


def features(a, u, j, t, arm, weeks):
    if arm in REFERENCES and arm not in ["lear", "tiny"]:
        return None
    d = design(
        a,
        u,
        j,
        t,
        {"lear": "calendar", "tiny": "calendar", "refit": "calendar"}.get(arm, arm),
        weeks,
    )
    return np.column_stack(list(d.values())).astype("f")


def ref(a, u, j, t, arm):
    h = a["hist"]
    delta = t - u
    sc = a["week"][u, j]
    if arm == "latest":
        return a["recent"][u - 1, j] / sc
    if arm == "climatology":
        return a["means"][a["slotweek"][t], j] / sc
    base = t - (1 + delta // 336) * 336
    if arm == "lastweek":
        return h[base, j] / sc
    if arm == "ewma":
        out = np.zeros(len(u), "f")
        w = 0.5 ** (np.arange(8) / 2.0)
        for k, r in enumerate(w / w.sum()):
            out += r * h[base - 336 * k, j]
        return out / sc
    if arm == "sarima":
        phi = a["ar"][336][j]
        err = h[u - 1, j] - h[u - 337, j]
        return (
            h[base, j]
            + err * (phi ** (delta + 1) + np.where(delta >= 336, phi ** ((delta % 336) + 1), 0))
        ) / sc
    raise KeyError(arm)


def kde(a, u, j, t, hol):
    # Gaussian kernel mixture by site, weekday and slot. The holiday variant
    # replaces the weekday component with all estimation-period holidays.
    from scipy.ndimage import gaussian_filter1d

    if "_kde" not in a:
        tr, te = a["split"][:2]
        y = a["y"][tr:te] / a["scale"]
        code = a["slotweek"][tr:te]
        bank = a["holiday"][tr:te] > 0
        out = np.empty((384, len(a["scale"]), len(P)), "f")
        for i in range(384):
            sub = y[code == i] if i < 336 else y[bank & (code % 48 == i - 336)]
            for s, z in enumerate(sub.T):
                x = z[np.isfinite(z)]
                if not len(x):
                    out[i, s] = out[i % 336, s] if i >= 336 else 1
                    continue
                bw = max(0.01, 1.06 * np.std(x) * len(x) ** (-0.2))
                low, high = x.min() - 5 * bw, x.max() + 5 * bw
                counts, edges = np.histogram(x, 512, range=(low, high))
                cdf = gaussian_filter1d(
                    counts.astype(float), bw * 512 / (high - low), mode="constant"
                ).cumsum()
                out[i, s] = np.interp(P, cdf / cdf[-1], edges[1:])
        a["_kde"] = np.maximum(0, out)
    group = np.where(hol & (a["holiday"][t] > 0), 336 + a["slot"][t].astype(int), a["slotweek"][t])
    return a["_kde"][group, j]


def learner(arm, x, y, j):
    if arm in REFERENCES and arm not in ["lear", "tiny"]:
        return None
    if arm == "lear":
        from sklearn.linear_model import Lasso
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return {
            s: make_pipeline(StandardScaler(), Lasso(alpha=0.002, max_iter=1500)).fit(
                np.nan_to_num(x[j == s]), y[j == s]
            )
            for s in np.unique(j)
        }
    if arm == "tiny":
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(48, 32),
                batch_size=1024,
                early_stopping=True,
                max_iter=40,
                random_state=2026,
            ),
        ).fit(np.nan_to_num(x), y)
    import lightgbm as lgb

    return lgb.train(
        {
            "objective": "regression_l1",
            "num_leaves": 31,
            "num_threads": 1,
            "min_data_in_leaf": 100,
            "learning_rate": 0.085,
            "verbosity": -1,
            "seed": 342,
            "force_col_wise": True,
        },
        lgb.Dataset(x, label=y),
        num_boost_round=90,
    )


def predict(model, a, u, j, t, arm, x):
    if model is None:
        return ref(a, u, j, t, arm)
    if arm == "lear":
        p = np.zeros(len(j))
        for s in np.unique(j):
            m = j == s
            p[m] = model[s].predict(np.nan_to_num(x[m]))
        return p
    if arm == "tiny":
        return model.predict(np.nan_to_num(x))
    return model.predict(x, num_threads=1)


def calibrate(v, e, n, by_site):
    u, j, t = v
    block = np.searchsorted(F, t - u, side="right") - 1
    out = np.empty((n, len(F) - 1, len(P)), "f")
    for k in range(len(F) - 1):
        m = block == k
        pool = np.quantile(e[m], P)
        out[:, k] = pool
        if by_site:
            for site in range(n):
                vals = e[m & (j == site)]
                if len(vals) >= 64:
                    out[site, k] = np.quantile(vals, P)
    return out


class Fit:
    def __init__(self, a, key, *, deadline=END):
        self.arm, self.axis, self.weeks = splitarm(key)
        self.a = a
        n = len(a["scale"])
        self.g = (
            np.arange(n)
            if self.axis == "site"
            else a["trust"]
            if self.axis == "trust"
            else np.zeros(n, int)
        )
        tr, te, val, ve, ts, stop = a["split"]
        assert te < val and ve < ts - 15
        self.fits = {}
        self.q = np.empty((n, len(F) - 1, len(P)), "f")
        self.last = ts - 15
        if "kde" in self.arm:
            return
        train = sample(a, tr, te, 320000, 20261)
        valid = sample(a, val, ve, 220000, 20262)
        x = features(a, *train, self.arm, self.weeks)
        z = features(a, *valid, self.arm, self.weeks)

        def y(ix):
            u, j, t = ix
            return a["y"][t, j] / a["week"][u, j]

        for g in np.unique(self.g):
            if deadline is not None and time.time() > deadline - 240:
                raise TimeoutError("CPU window")
            keep = self.g == g
            itr = (
                ~keep[train[1]] if self.axis in ["site", "trust"] else np.ones(len(train[0]), bool)
            )
            iva = (
                ~keep[valid[1]] if self.axis in ["site", "trust"] else np.ones(len(valid[0]), bool)
            )
            if self.axis in ["site", "trust"]:
                assert not keep[train[1][itr]].any() and not keep[valid[1][iva]].any()
            model = learner(self.arm, None if x is None else x[itr], y(train)[itr], train[1][itr])
            self.fits[g] = model
            v = tuple(i[iva] for i in valid)
            err = y(valid)[iva] - predict(model, a, *v, self.arm, None if z is None else z[iva])
            self.q[keep] = calibrate(v, err, n, not self.axis)[keep]

    def forecast(self, b, offsets=None):
        """Return all native levels for selected issue offsets (default all 48)."""
        a = self.a
        n = len(a["scale"])
        if offsets is None:
            offsets = np.arange(48, dtype=np.int32)
        offsets = np.asarray(offsets, dtype=np.int32)
        if offsets.ndim != 1 or len(offsets) == 0 or np.any((offsets < 0) | (offsets >= 48)):
            raise ValueError("Issue offsets must be in [0, 47]")
        u, j, t = np.indices((len(offsets), n, H), dtype=np.int32).reshape(3, -1)
        u = offsets[u]
        u += b
        t = np.minimum(u + t, a["split"][-1] - 1)
        q = np.empty((len(j), len(P)), dtype="f")
        if self.arm == "refit" and b >= self.last + 28 * 48:
            # Expanding training through the previous completed interval.
            train = sample(a, a["split"][0], b, 320000, 20261)
            assert train[-1].max() < b
            x = features(a, *train, self.arm, self.weeks)
            i, k, target = train
            self.fits[0] = learner(self.arm, x, a["y"][target, k] / a["week"][i, k], k)
            self.last = b
        for start in range(0, len(j), 131072):
            sl = slice(start, start + 131072)
            i, k, target = u[sl], j[sl], t[sl]
            if "kde" in self.arm:
                q[sl] = kde(a, i, k, target, self.arm == "holidaykde")
                continue
            x = features(a, i, k, target, self.arm, self.weeks)
            if len(self.fits) == 1:
                point = predict(self.fits[0], a, i, k, target, self.arm, x)
            else:
                point = np.zeros(len(i), "f")
                for g in np.unique(self.g[k]):
                    ok = self.g[k] == g
                    point[ok] = predict(self.fits[g], a, i[ok], k[ok], target[ok], self.arm, x[ok])
            q[sl] = (point[:, None] + self.q[k, bins(a, i, k, target)]) * (
                a["week"][i, k] / a["scale"][k]
            )[:, None]
        np.maximum(q, 0, out=q)
        if not np.isfinite(q).all():
            raise ValueError(f"{self.arm}: non-finite forecast")
        return q.reshape(len(offsets), n, H, len(P))


def dataset(visit=False, long=False):
    a = prepare_inputs(load("visit" if visit else "main"), visit)
    if long:
        from week import attach

        attach(a, visit)
    return a


def smoke():
    a = dataset()
    b = a["anchors"][2]
    for key in ["sarima", "calendar", "full", "krigewx"]:
        t0 = time.time()
        f = Fit(a, key)
        q = f.forecast(b)
        m = evaluate(a, b, q)
        del q
        print(
            key,
            round(time.time() - t0, 2),
            m["scores"][:, 0, 0, 0].sum(),
            m["scores"][:, 0, 0, 1].sum(),
            flush=True,
        )
    v = dataset(True)
    f = Fit(v, "visits")
    m = evaluate(v, v["anchors"][0], f.forecast(v["anchors"][0]))
    print("visits", m["scores"][:, 0, 0, 0].sum())


if __name__ == "__main__":
    smoke()

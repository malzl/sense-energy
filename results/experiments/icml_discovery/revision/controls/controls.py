"""Chronological controls and calibration of demand functionals. Run on CPU."""

import os

for lib in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "NUMBA"):
    os.environ[lib + "_NUM_THREADS"] = "1"
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from kernels import allowance, block_reductions, laws, mass, matrices, quantities, solve

PUBLIC = (
    "proenfo_gfc12",
    "proenfo_gfc14",
    "proenfo_gfc17",
    "ercot_1H",
    "entsoe_1H",
    "neso",
    "europe",
)
CLINICAL = ("sites", "trusts", "nhs")
CANDIDATES = (
    "original",
    "light",
    "moderate",
    "smooth",
    "twice",
    "rough",
    "common",
    "partial",
    "strong",
)
LEVELS = (0.50, 0.80, 0.90, 0.95)


def load_panel(folder, task, part):
    src = "archive" if task == "nhs" else "chronos"
    local = f"{src}_{task}_{part}"
    file = folder / f"{local}_x.npz"
    if file.exists():
        m = pd.read_csv(folder / f"{local}_meta.csv")
        with np.load(file) as data:
            d = {"h": data["h"], "y": data["y"]}
        d.update(
            series=m.j.to_numpy(),
            block=m.b.to_numpy(),
            day=m.day.to_numpy(),
            cluster=m.cluster.to_numpy(),
            weekday=m.week.to_numpy(),
        )
        if task == "nhs" and part == "test":
            d["day"] = d["day"] + 365
    else:
        p = f"{part}.npz" if task == "neso" else f"{task}_{part}.npz"
        with np.load(folder / p) as data:
            d = dict(data)
        n = len(d["y"])
        if task == "neso":
            d["series"] = np.zeros(n, int)
            d["block"] = np.arange(n) // 2
        # Public arrays have complete weekly sequences, ordered within series.
        ix = pd.Series(d["series"])
        weeks = ix.groupby(ix).cumcount().to_numpy()
        if part == "train":
            weeks -= ix.groupby(ix).transform("size").to_numpy()
        d.update(day=weeks * 7, cluster=d["series"], weekday=np.zeros(n, int))
    assert d["h"].shape == (len(d["series"]), 28, d["y"].shape[-1])
    assert np.isfinite(d["h"]).all() and np.isfinite(d["y"]).all()
    return d


def fit_weights(data, task, kind, archived=None):
    if archived is not None:
        src = "archive" if task == "nhs" else "chronos"
        v = pd.read_csv(archived / f"{task}_{src}_weights.csv")
        w = v.loc[v.method == kind, list(CANDIDATES)].to_numpy().ravel()
    else:
        q = matrices(data, kind, True)
        m = mass(data)
        scale = np.einsum("i,ih->h", m, q[:, :, 0, 0])
        b = (q / scale[None, :, None, None])[:, 1:].mean(1)
        w = solve(np.einsum("i,ijk->jk", m, b))
    assert len(w) == 9 and np.isclose(w.sum(), 1) and w.min() >= 0
    return w / w.sum()


def minimum(z):
    """Minimum feasible peak for 20% power and two hours of energy."""
    a = np.sort(z, axis=-1)[..., ::-1]
    c = 0.8 if z.shape[-1] == 48 else 0.4
    h = (a.cumsum(-1) - c) / np.arange(1, z.shape[-1] + 1)
    return np.maximum.reduce([a[..., 0] - 0.2, h.max(-1), np.zeros(a.shape[:-1])])


def targets(z):
    return np.concatenate([quantities(z), minimum(z)[..., None]], axis=-1)


def summarize(x, y, w=None):
    """Scores, CDF at the observation and nominal quantile failures. Inputs on the normalised scale."""
    assert x.ndim == 2 and y.shape == (len(x),)
    if w is None:
        z = np.sort(x, axis=1)
        wt = np.full((1, x.shape[1]), 1 / x.shape[1])
    else:
        ix = x.argsort(1)
        z = np.take_along_axis(x, ix, axis=1)
        wt = np.take_along_axis(np.broadcast_to(w, x.shape), ix, axis=1)
    np.testing.assert_allclose(wt.sum(1), 1, atol=1.0e-10, rtol=0.0)
    cdf = np.cumsum(wt, axis=1)
    # CRPS: exact empirical score, including all zero self-distances.
    loss = 100 * np.sum(wt * (np.abs(z - y[:, None]) - z * (2 * cdf - wt - 1)), axis=1)
    assert loss.min() > -1.0e-7
    out = dict(
        crps=loss,
        mu=100 * np.sum(wt * z, axis=1),
        truth=100 * y,
        below_min=100.0 * (y < z[:, 0]),
        above_max=100.0 * (y > z[:, -1]),
    )
    for q in LEVELS:
        d = round(100 * q)
        loc = (cdf < q - 1.0e-12).sum(axis=1)
        pred = z[np.arange(len(y)), loc]
        diff = y - pred
        out[f"short{d}"] = 100.0 * (diff > 0)
        out[f"pin{d}"] = 100.0 * np.maximum(q * diff, (q - 1) * diff)
    # Exact expected decile occupancy if the PIT is randomised at ties.
    left = (wt * (z < y[:, None])).sum(1)
    right = (wt * (z <= y[:, None])).sum(1)
    pit = np.zeros((len(y), 10))
    tie = right - left > 1.0e-11
    bins = np.minimum(9, np.maximum(0, (left * 10 + 1.0e-10).astype(int)))
    pit[np.arange(len(y)), bins] = 1.0
    if tie.any():
        b = np.arange(11) / 10
        r = np.clip((b[None] - left[tie, None]) / (right - left)[tie, None], 0, 1)
        pit[tie] = np.diff(r, axis=1)
    np.testing.assert_allclose(pit.sum(1), 1, atol=1.0e-9, rtol=0.0)
    out.update({f"pit_{i + 1}": 100 * pit[:, i] for i in range(10)})
    return out


def append(store, method, variable, values):
    for k, v in values.items():
        store.setdefault((method, variable, k), []).append(v)


def pick(d):
    return (d >= d.max(1, keepdims=True) - 1.0e-12).argmax(1)


def take(d, idx):
    return d[np.arange(len(d)), idx]


def fixed_schedule(train, test):
    reward = block_reductions(train["y"])
    pooled = pick((mass(train) @ reward)[None])[0]
    lookup = {}
    for j in np.unique(train["series"]):
        lookup[j] = pick(reward[train["series"] == j].mean(0, keepdims=True))[0]
    return np.array([lookup.get(j, pooled) for j in test["series"]])


def ensemble(train, test, weights, stats):
    """Distributions for the same selected schedule and for each method's preferred schedule."""
    fixed = fixed_schedule(train, test)
    events = []
    for lo in range(0, len(test["y"]), 96):
        sl = slice(lo, lo + 96)
        z = test["h"][sl]
        y = test["y"][sl]
        realised = block_reductions(y)
        outcome = targets(y)
        ref = block_reductions(z)
        base = ref.mean(1)
        original = pick(base)
        r0 = take(realised, original)
        b0 = take(base, original)
        for label in ("history", "budget", "free"):
            if label == "history":
                s = z[:, None]
                prob = np.ones(1)
            else:
                p = allowance(z, True) if label == "budget" else -np.inf
                keep = weights[label] > 1.0e-12
                s = np.stack(
                    [a for k, a in enumerate(laws(z, p, lo + 1709)) if keep[k]], axis=1
                )
                prob = weights[label][keep]
                prob = prob / prob.sum()
            gain = block_reductions(s)
            if label != "free":
                np.testing.assert_allclose(
                    gain,
                    np.broadcast_to(ref[:, None], gain.shape),
                    atol=1.0e-11,
                    rtol=0.0,
                )
                pref = base
            else:
                pref = np.einsum("j,ijk->ik", prob, gain.mean(2))
            own = pick(pref)
            g0 = gain[np.arange(len(z)), :, :, original]
            go = gain[np.arange(len(z)), :, :, own]
            proj = targets(s)
            win = take(realised, own)
            wt = np.repeat(prob, 28) / 28
            for metric, values, obs in (
                ("ramp", proj[..., 2], outcome[:, 2]),
                ("peak", proj[..., 0], outcome[:, 0]),
                ("minimum", proj[..., 3], outcome[:, 3]),
                ("post_common", proj[..., 0] - g0, outcome[:, 0] - r0),
                ("post_own", proj[..., 0] - go, outcome[:, 0] - win),
                ("gain_common", g0, r0),
            ):
                append(
                    stats, label, metric, summarize(values.reshape(len(y), -1), obs, wt)
                )
            if label == "free":
                oracle = realised.max(1)
                best = take(pref, own)
                alt = take(base, own)
                events.append(
                    pd.DataFrame(
                        dict(
                            changed=100.0 * (original != own),
                            strict=100.0 * (alt < b0 - 1.0e-10),
                            oracle=100 * oracle,
                            history=100 * r0,
                            free=100 * win,
                            fixed=100 * take(realised, fixed[sl]),
                            free_minus_history=100 * (win - r0),
                            history_minus_fixed=100 * (r0 - take(realised, fixed[sl])),
                            history_expected_history=100 * b0,
                            history_expected_free=100 * alt,
                            free_expected_free=100 * best,
                            free_expected_history=100 * take(pref, original),
                            regret_history_law=100 * (b0 - alt),
                            regret_free_law=100 * (best - take(pref, original)),
                            hit_history=100.0 * (r0 > 0),
                            hit_free=100.0 * (win > 0),
                            regret_history_oracle=100 * (oracle - r0),
                            regret_free_oracle=100 * (oracle - win),
                        )
                    )
                )
    return pd.concat(events, ignore_index=True)


def climatology(train, test, stats):
    """Use past realised values with their own pre-issue normalisation."""
    lag = 7 if test["y"].shape[-1] == 168 else 2
    assert train["day"].max() + lag <= test["day"].min()
    past = targets(train["y"])
    seen = targets(test["y"])
    pooled = np.vstack((past, seen))
    series = np.r_[train["series"], test["series"]]
    day = np.r_[train["day"], test["day"]]
    n = len(past)
    idx_train = []
    idx_rolling = []
    for j, d in zip(test["series"], test["day"]):
        # If a clinical series has no training case, use the pre-test panel only.
        pool = np.flatnonzero(series[:n] == j)
        if not len(pool):
            pool = np.arange(n)
        idx_train.append(pool)
        prior = np.flatnonzero((series == j) & (day + lag <= d))
        keep = prior[day[prior].argsort(kind="stable")[-28:]] if len(prior) else pool
        assert np.all(day[keep] + lag <= d)
        idx_rolling.append(keep)
    for name, ids in [("climate_fit", idx_train), ("climate28", idx_rolling)]:
        lengths = np.array(list(map(len, ids)))
        for k, metric in [(0, "peak"), (2, "ramp"), (3, "minimum")]:
            rec = {}
            for m in np.unique(lengths):
                subset = np.flatnonzero(lengths == m)
                at = np.stack([ids[i] for i in subset])
                for key, val in summarize(pooled[at, k], seen[subset, k]).items():
                    rec.setdefault(key, np.empty(len(test["y"])))[subset] = val
            append(stats, name, metric, rec)


def features(d):
    blocks = []
    for i in range(0, len(d["y"]), 256):
        x = d["h"][i : i + 256]
        med = np.median(x, axis=1)
        dev = x.std(1)
        profiles = np.stack([med, dev], axis=1)
        change = np.abs(np.diff(profiles, axis=2))
        features = [
            p.reshape(len(x), -1)
            for p in (
                profiles.min(2),
                profiles.mean(2),
                profiles.std(2),
                profiles.max(2),
                change.mean(2),
                change.std(2),
                change.max(2),
            )
        ]
        # Characterise uncertainty in extreme levels without using any trajectory ranks.
        features += [targets(np.sort(x, axis=1)[:, [3, 24]]).reshape(len(x), -1)]
        features.append(minimum(med))
        if x.shape[-1] == 48:
            features.append(np.eye(7)[d["weekday"][i : i + 256]])
        blocks.append(np.column_stack(features))
    return np.concatenate(blocks)


def forest(train, test, stats):
    """Distributional trees with uniform empirical weights within the reached training leaf."""
    from sklearn.ensemble import ExtraTreesRegressor
    from scipy.sparse import csr_matrix

    x = features(train)
    xt = features(test)
    a = targets(train["y"])
    b = targets(test["y"])
    for k, metric in [(0, "peak"), (2, "ramp"), (3, "minimum")]:
        model = ExtraTreesRegressor(
            n_estimators=128,
            min_samples_leaf=6,
            max_features=0.75,
            bootstrap=False,
            n_jobs=1,
            random_state=413,
        )
        model.fit(x, a[:, k])
        leaves = model.apply(x)
        query = model.apply(xt)
        # Unique leaf indices per tree. A matrix product sums weights over trees.
        offsets = np.r_[0, np.cumsum(leaves.max(0) + 1)]

        def csr(index):
            n, t = index.shape
            return csr_matrix(
                (np.ones(n * t), (index + offsets[:-1]).ravel(), np.arange(n + 1) * t),
                shape=(n, offsets[-1]),
            )

        left = csr(leaves)
        cnt = left.sum(0).A1
        rhs = left.multiply(1 / np.maximum(cnt, 1)).T.tocsr()
        for i in range(0, len(xt), 128):
            q = query[i : i + 128]
            sparse = (csr(q) @ rhs).tocsr()
            size = np.diff(sparse.indptr)
            ix = np.zeros((len(q), size.max()), dtype=int)
            wt = np.zeros_like(ix, dtype=float)
            rr = np.repeat(np.arange(len(size)), size)
            cc = np.arange(size.sum()) - np.repeat(sparse.indptr[:-1], size)
            ix[rr, cc] = sparse.indices
            wt[rr, cc] = sparse.data / 128
            # Repeated values of zero mass must not alter underflow and overflow counts.
            ix = np.where(wt > 0, ix, ix[:, :1])
            append(
                stats,
                "direct_forest",
                metric,
                summarize(a[ix, k], b[i : i + 128, k], wt),
            )


class Paired:
    """Common time and series weights resampled in pairs, with shared trust weights at sites."""

    def __init__(self, test):
        self.m = mass(test)
        _, ix, j = np.unique(test["series"], return_index=True, return_inverse=True)
        cluster = pd.factorize(test["cluster"][ix])[0]
        _, b = np.unique(test["block"], return_inverse=True)
        self.s = j.max() + 1
        self.idx = b * self.s + j
        self.b = b.max() + 1
        self.n = self.b * self.s
        self.t = np.random.default_rng(413).exponential(size=(3999, self.b))
        w = np.random.default_rng(1324).exponential(size=(3999, cluster.max() + 1))[
            :, cluster
        ]
        c = self.count(np.ones(len(j)))
        self.w = (w / w.sum(axis=1, keepdims=True)) / (self.t @ c)
        self.j = j

    def count(self, v):
        return np.bincount(self.idx, weights=v, minlength=self.n).reshape(
            self.b, self.s
        )

    def estimate(self, v, cond=None):
        d = (self.t @ self.count(v)) * self.w
        mean = self.m @ v
        if cond is None:
            draws = d.sum(1)
        else:
            c = self.count(cond)
            d = self.t @ self.count(v * cond)
            draws = (d * self.w).sum(1) / ((self.t @ c) * self.w).sum(1)
            mean = (self.m @ (v * cond)) / (self.m @ cond)
        low, high = np.quantile(draws, [0.025, 0.975])
        return mean, low, high


def aggregate(task, test, stats, events):
    paired = Paired(test)
    m = paired.m
    agg = {k: np.concatenate(v) for k, v in stats.items()}
    # Avoid artefacts when checking a zero difference between identical laws.
    for target in ("peak", "minimum", "post_common", "post_own", "gain_common"):
        for (name, t, key), v in list(agg.items()):
            if (name, t) != ("budget", target):
                continue
            u = agg["history", t, key]
            if key == "crps":
                np.testing.assert_allclose(v, u, atol=1.0e-9, rtol=0.0)
            agg[name, t, key] = u.copy()
    names = sorted({key[:2] for key in agg})
    rows = []
    diffs = []
    welfare = []
    for label, metric in names:
        row = dict(
            task=task,
            method=label,
            target=metric,
            N=len(m),
            series=paired.s,
            blocks=paired.b,
        )
        for (l, t, key), v in agg.items():
            if l != label or t != metric:
                continue
            row[key] = m @ v
            if key in ("short90", "short95"):
                _, row[key + "_low"], row[key + "_high"] = paired.estimate(v)
        rows.append(row)
        if label != "budget" or metric == "post_own":
            continue
        for ref, t in names:
            if ref == label or t != metric:
                continue
            for key in ("crps", "pin90", "pin95"):
                a = agg[label, t, key]
                b = agg[ref, t, key]
                mean, lo, hi = paired.estimate(a - b)
                d = np.bincount(paired.j, weights=a - b)
                diffs.append(
                    dict(
                        task=task,
                        method=label,
                        ref=ref,
                        target=t,
                        metric=key,
                        mean=m @ a,
                        ref_mean=m @ b,
                        diff=mean,
                        low=lo,
                        high=hi,
                        skill=100 * (1 - (m @ a) / (m @ b)),
                        wins=(d < -1.0e-10).sum(),
                        N=len(m),
                        series=paired.s,
                        blocks=paired.b,
                    )
                )
    for sample, mask in [("all", None), ("changed", (events.changed > 0).to_numpy())]:
        if mask is not None and not mask.any():
            continue
        row = dict(
            task=task,
            sample=sample,
            cases=len(m) if mask is None else mask.sum(),
            series=paired.s,
            blocks=paired.b,
        )
        for name, val in events.items():
            row[name], row[name + "_low"], row[name + "_high"] = paired.estimate(
                val.to_numpy(), mask
            )
        row["original_oracle_pct"] = (
            100 * row["history"] / row["oracle"] if row["oracle"] > 0 else np.nan
        )
        welfare.append(row)
    return (pd.DataFrame(rows), pd.DataFrame(diffs), pd.DataFrame(welfare))


def score_dict(stats):
    """Match the cap study's method and metric fields for paired comparison."""
    out = {}
    alias = {"history": "original9", "budget": "budget9", "free": "free9"}
    for (name, target, key), data in stats.items():
        var = "limit" if target == "minimum" else target
        if key == "crps":
            metric = var
        elif key == "mu":
            metric = var + "_mean"
        elif key.startswith("pin"):
            metric = var + "_loss" + key[3:]
        elif key.startswith("short"):
            metric = var + "_above" + key[5:]
        else:
            continue
        out.setdefault(alias.get(name, name), {})[metric] = np.concatenate(data)
    for var in ["limit", "peak", "post_common", "post_own", "gain_common"]:
        for key in out["original9"]:
            if key == var or key.startswith(var + "_"):
                out["budget9"][key] = out["original9"][key]
    return out


def read_scores(folder, task):
    """Read the private controls cache written by --private."""
    with np.load(Path(folder) / (task + "_controls.npz")) as data:
        out = {}
        for key in data.files:
            label, metric = key.split("__", 1)
            out.setdefault(label, {})[metric] = data[key]
    return out


def run(task, folder, output, archived=None, private=None):
    tr = load_panel(folder, task, "train")
    te = load_panel(folder, task, "test")
    print(task, "fit", len(tr["y"]), "test", len(te["y"]), flush=True)
    stats = {}
    climatology(tr, te, stats)
    forest(tr, te, stats)
    weights = {k: fit_weights(tr, task, k, archived) for k in ("budget", "free")}
    events = ensemble(tr, te, weights, stats)
    summary, delta, welfare = aggregate(task, te, stats, events)
    if private is not None:
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        scores = score_dict(stats)
        np.savez(
            private / (task + "_controls.npz"),
            **{
                name + "__" + metric: v
                for name, d in scores.items()
                for metric, v in d.items()
            },
        )
    output.mkdir(exist_ok=True, parents=True)
    for name, rows in [
        ("coverage", summary),
        ("paired", delta),
        ("decisions", welfare),
    ]:
        rows.to_csv(output / f"{task}_{name}.csv", index=False)
    print(
        summary.query('target in ("ramp","peak","minimum")')
        .pivot(index="method", columns="target", values="crps")
        .round(3)
        .to_string(),
        flush=True,
    )
    print(
        welfare[
            [
                "sample",
                "history",
                "fixed",
                "free",
                "oracle",
                "regret_history_law",
                "original_oracle_pct",
            ]
        ]
        .round(3)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--tasks", nargs="+", default=list(PUBLIC))
    p.add_argument(
        "--archived", type=Path, help="Use stored fixed weights instead of refitting"
    )
    p.add_argument(
        "--private",
        type=Path,
        help="Local directory for per-case loss vectors. Never distribute.",
    )
    args = p.parse_args()
    for task in args.tasks:
        run(task, args.input, args.output, args.archived, args.private)

"""Can cross-site covariance estimates improve forecasts of coincident peaks?

Run from the repository root with .venv/bin/python -B. The input archive is read
only. Only aggregate verification metrics and sample counts are written.
"""

import os
import sys
from pathlib import Path

for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.special import ndtri, softmax  # noqa: E402

HERE = Path(__file__).resolve().parent
REFERENCE = Path.cwd() / "results/papers/clinical_forecasting/hierarchy"
sys.path.insert(0, str(REFERENCE))
import _paths as H  # noqa: E402
import compute as C  # noqa: E402

K = C.K
HISTORY = 112
PRIOR = 28
BANDS = 4
MODES = (
    "empirical",
    "shuffled_sites",
    "shrinkage",
    "peak_weights",
    "calendar",
    "similar_profiles",
    "gaussian",
)
ARMS = ("temperature", "flag")


def ranks(a):
    """Sort ties in chronological order. Historical dates are on the first axis."""
    return np.argsort(np.argsort(a, axis=0, kind="stable"), axis=0)


def summaries(order):
    """Gaussian rank scores, averaged over clock bands. Shape (bands, days, sites)."""
    u = ndtri((order + 0.5) / len(order))
    x = u.reshape(len(order), order.shape[1], BANDS, 48 // BANDS).mean(-1).transpose(2, 0, 1)
    x -= x.mean(axis=1, keepdims=True)
    return x / np.maximum(x.std(axis=1, keepdims=True), 1e-8)


def covariance(x):
    return x.transpose(0, 2, 1) @ x / x.shape[1]


def estimate(archive):
    """Shrink the empirical correlation in each band towards the identity."""
    n, sites, _ = archive.shape
    return (n * covariance(summaries(ranks(archive))) + PRIOR * np.eye(sites)) / (n + PRIOR)


def roots(a):
    """Symmetric matrix root and inverse root for each time band."""
    values, vectors = np.linalg.eigh(a)
    values = np.sqrt(np.maximum(values, 1e-10))[:, None, :]
    vt = vectors.transpose(0, 2, 1)
    return (vectors * values) @ vt, (vectors / values) @ vt


def recolour(x, target):
    """Gaussian optimal transport gives a least-displacement covariance adjustment."""
    root, inv = roots(covariance(x))
    inner, _ = roots(root @ target @ root)
    return x @ (inv @ inner @ inv)


def assignment(x, z, weights):
    """Find one permutation per site for all 48 half-hours, never change path values."""
    # Cost for every target rank vector and original path. Weight the four bands together.
    d2 = (z[:, :, None, :] - x[:, None, :, :]) ** 2
    costs = (weights[:, None, None, None] * d2).sum(axis=0).transpose(2, 0, 1)
    idx = np.array([linear_sum_assignment(c)[1] for c in costs])
    assert np.all(np.sort(idx, axis=1) == np.arange(K))
    return idx


def gaussian_targets(archive, rng):
    """Estimate full joint covariance of all four bands, including cross-band dependence."""
    n, sites, _ = archive.shape
    x = summaries(ranks(archive)).transpose(1, 2, 0).reshape(n, -1)
    raw = x.T @ x / n
    owner = np.repeat(np.arange(sites), BANDS)
    separate = np.where(owner[:, None] == owner, raw, 0.0)
    target = (n * raw + PRIOR * separate) / (n + PRIOR)
    lower = np.linalg.cholesky(target + np.eye(sites * BANDS) * 1e-8)
    z = rng.normal(size=(H.SHUFFLES, K, sites * BANDS)) @ lower.T
    return z.reshape(H.SHUFFLES, K, sites, BANDS).transpose(0, 3, 1, 2)


def reorder(q, obs, current, donors, scales, nonwork, stop, seed):
    """Alter only the matching of existing site paths across a trust."""
    err = (obs - q[..., 6]) / np.maximum(q[..., 11] - q[..., 1], 0.01 * scales[None, :, None])
    truth = obs[current].sum(axis=1)
    margins = H.interpolate(C.MID, H.TAU, q[current])
    matrices = {key: np.empty((len(current), 48, K)) for key in MODES[2:]}
    rng = np.random.default_rng(seed)
    matrices["gaussian"] = np.empty((H.SHUFFLES, len(current), 48, K))
    stats = []
    matched = np.empty_like(matrices["shrinkage"])
    for row, i in enumerate(current):
        n = stop[i]
        # The archive ends at D-2, even if D-1 observations exist in the file.
        assert n <= i and np.array_equal(donors[row], np.arange(n - K, n))
        ix = np.arange(max(0, n - HISTORY), n)
        recent = ranks(err[donors[row]])
        x = summaries(recent)
        paths = np.take_along_axis(margins[row], recent.transpose(1, 2, 0), axis=-1)
        matched[row] = paths.sum(axis=0)
        assert np.allclose(np.sort(paths, axis=-1), margins[row], atol=1e-10, rtol=0)
        # Select dates with comparable forecasts, using no current-day observations.
        dist = ((q[ix, :, :, 6] - q[i, :, :, 6]) / scales[None, :, None]) ** 2
        chosen = np.sort(ix[np.argsort(dist.mean(axis=(1, 2)), kind="stable")[:K]])
        similar = summaries(ranks(err[chosen]))
        target = estimate(err[ix])
        adjusted = recolour(x, target)
        same = ix[nonwork[ix] == nonwork[i]]
        # When fewer than 28 similar days are available, use the pooled estimate.
        conditional = recolour(x, estimate(err[same])) if len(same) >= K else adjusted
        # The peak weighting depends only on current forecast quantiles.
        centre = q[i, :, :, 6].sum(axis=0)
        scale = np.maximum(0.10 * centre.max(), 1e-6)
        weights = softmax(centre / scale).reshape(BANDS, -1).sum(axis=1)
        equal = np.ones(BANDS) / BANDS
        for key, z, w in (
            ("shrinkage", adjusted, equal),
            ("peak_weights", adjusted, weights),
            ("calendar", conditional, equal),
            ("similar_profiles", similar, equal),
        ):
            perm = assignment(x, z, w)
            newpaths = np.take_along_axis(paths, perm[:, None, :], axis=-1)
            # A common inverse permutation recovers every original path at every site.
            assert np.array_equal(
                np.take_along_axis(newpaths, perm.argsort(1)[:, None, :], -1), paths
            )
            matrices[key][row] = newpaths.sum(axis=0)
            stats.append((key, len(ix), len(same) >= K, (perm != np.arange(K)).mean()))
        # A stronger sensitivity replaces the template, instead of adjusting existing ranks.
        changed = []
        for v, z in enumerate(gaussian_targets(err[ix], rng)):
            perm = assignment(x, z, equal)
            matrices["gaussian"][v, row] = np.take_along_axis(paths, perm[:, None, :], -1).sum(
                axis=0
            )
            changed.append((perm != np.arange(K)).mean())
        stats.append(("gaussian", len(ix), len(same) >= K, np.mean(changed)))
    gaussian = matrices.pop("gaussian")
    scores = {
        key: H.from_paths(truth, sums, C.MID, scales.sum())
        for key, sums in {"empirical": matched, **matrices}.items()
    }
    scores["gaussian"] = np.mean(
        [H.from_paths(truth, sums, C.MID, scales.sum()) for sums in gaussian], axis=0
    )
    return scores, stats


def collect():
    frame = pd.read_parquet(C.R / "cases/d01.parquet")
    cases = frame.loc[frame.split.eq("test") & frame.eligible].reset_index(drop=True)
    cases["row"] = np.arange(len(cases))
    roster = pd.read_csv(C.R / "roster.csv")
    groups = [g.sort_values("j") for _, g in roster.groupby("trust") if len(g) > 1]
    banks = {
        arm: np.load(C.R / f"forecasts/d01/{H.MODELS['chronos', arm]}.npy", mmap_mode="r")
        for arm in ARMS
    }
    assert all(len(q) == len(cases) for q in banks.values())
    with np.load(C.R / "panel.npz") as a:
        y = a["y"]
        holidays = a["holiday"]
    data = {
        (arm, key): np.full((C.N, len(groups), 2, len(H.STATS)), np.nan)
        for arm in ARMS
        for key in MODES
    }
    stats = []
    complete = 0
    for r, group in enumerate(groups):
        valid = cases.j.isin(group.j) & cases.observed.eq(48) & ~cases.clock_change
        idx = cases[valid].pivot(index="day", columns="j", values="row").reindex(columns=group.j)
        rows = idx.dropna().to_numpy(dtype=int)
        first = cases["first"].to_numpy()[rows[:, 0]]
        last = cases["last"].to_numpy()[rows]
        assert np.all(first[:, None] == cases["first"].to_numpy()[rows])
        assert np.all(first[:, None] - 16 == last)
        dates = pd.DatetimeIndex(cases.day.to_numpy()[rows[:, 0]])
        nonwork = (dates.weekday.to_numpy() >= 5) | (holidays[first] > 0)
        t = (dates - C.ORIGIN).days.to_numpy()
        assert np.all(np.diff(t) > 0) and np.all((t >= 0) & (t < C.N))
        stop = np.searchsorted(t, t - 2, side="right")
        cur = np.flatnonzero(stop >= K)
        donors = stop[cur, None] - K + np.arange(K)
        assert donors.min() >= 0 and np.all(t[donors] <= t[cur, None] - 2)
        assert np.all(first[donors[:, -1]] + 47 <= last[cur, 0])
        complete += len(t)
        obs = y[first[:, None, None] + np.arange(48), group.j.to_numpy()[None, :, None]].astype(
            float
        )
        assert np.isfinite(obs).all()
        scales = group.scale_kwh.to_numpy()
        for arm, bank in banks.items():
            q = np.maximum(bank[rows].astype(float), 0)
            assert np.isfinite(q).all() and (np.diff(q, axis=-1) >= 0).all()
            base = H.evaluate(q, obs, cur, donors, scales, H.SEED + r, shuffles=True)
            test, stage = reorder(q, obs, cur, donors, scales, nonwork, stop, H.SEED + 1000 + r)
            np.testing.assert_allclose(base["empirical"], test["empirical"], atol=1e-9, rtol=0)
            test["shuffled_sites"] = base["shuffled_sites"]
            for key, scores in test.items():
                data[arm, key][t[cur], r] = scores
            stats.extend((arm, *a) for a in stage)
    mask = np.isfinite(data["temperature", "empirical"][..., 0, 0])
    assert all((np.isfinite(v) == mask[..., None, None]).all() for v in data.values())
    assert (sum(map(len, groups)), len(groups), complete, mask.sum(), mask.any(1).sum()) == (
        71,
        12,
        2269,
        1924,
        311,
    )
    return (
        data,
        mask,
        pd.DataFrame(stats, columns=["arm", "method", "history", "same_type", "moved"]),
    )


def report(data, mask, stats):
    prev = (
        pd.read_csv(REFERENCE / "scores.csv")
        .query('model == "chronos"')
        .set_index(["arm", "method", "target"])
    )
    ops = {b: C.bootstrap(mask, b) for b in (7, 14, 28)}
    summary = ops[14]
    scores, pairs = [], []
    for (arm, method), vals in data.items():
        for h, target in enumerate(H.TARGETS):
            record = {"arm": arm, "method": method, "target": target}
            for m, metric in enumerate(H.STATS):
                result = summary(vals[..., h, m])
                record[metric] = result["estimate"]
                if method in ("empirical", "shuffled_sites"):
                    for field, key in (("", "estimate"), ("_lo", "lo"), ("_hi", "hi")):
                        assert (
                            abs(prev.loc[(arm, method, target), metric + field] - result[key])
                            < 1e-7
                        )
            scores.append(record)
            if method == "empirical":
                continue
            for m, metric in enumerate(H.STATS[:2]):
                for b in (7, 14, 28):
                    op = ops[b]
                    delta = vals[..., h, m] - data[arm, "empirical"][..., h, m]
                    pairs.append(
                        dict(
                            arm=arm,
                            method=method,
                            reference="empirical",
                            target=target,
                            metric=metric,
                            block_days=b,
                            **op(delta),
                        )
                    )
    scores, pairs = pd.DataFrame(scores), pd.DataFrame(pairs)
    info = stats.groupby(["arm", "method"], as_index=False).agg(
        trust_days=("history", "size"),
        median_history=("history", "median"),
        same_type_eligible=("same_type", "sum"),
        fraction_reassigned=("moved", "mean"),
    )
    info["trusts"] = mask.shape[1]
    info["dates"] = mask.any(1).sum()
    assert pairs.loc[pairs.block_days.eq(14), "draws"].eq(3999).all()
    for name, table in (("scores", scores), ("pairs", pairs), ("diagnostics", info)):
        table.to_csv(HERE / f"{name}.csv", index=False, float_format="%.8f")
    print("Both baselines, all aggregate metrics and intervals agree with hierarchy/scores.csv.")
    print(scores.query('target=="daily_peak"').round(5).to_string(index=False))
    print(pairs.query('metric=="crps" and block_days==14').round(5).to_string(index=False))
    print(info.round(4).to_string(index=False))


if __name__ == "__main__":
    report(*collect())

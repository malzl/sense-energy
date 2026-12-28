"""Fixed peak-score and forecast-distance penalties for 168-hour electricity demand."""

# ruff: noqa: E402
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRESERVED = HERE.parent / "preserved"
EXTENDED = HERE.parent / "extended"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("RUN_CACHE", str(HERE))
sys.path.insert(0, str(PRESERVED))
from repair import (
    CACHE,
    KEY,
    cached,
    checked,
    comparisons,
    configure,
    crps,
    grams,
    laws,
    mass,
    np,
    pd,
    solve,
    targets,
)
from windows import action, select, take

# isort: split
from additional import cc, panels

TASKS = (
    "neso",
    "europe",
    "proenfo_gfc12",
    "proenfo_gfc14",
    "proenfo_gfc17",
    "ercot_1H",
    "entsoe_1H",
)
LAMBDAS = (1, 5, 25, 100)
BASE = np.eye(len(KEY))[0]
NAMES = ("peak", "total", "ramp")


def inputs(task):
    if (CACHE / f"chronos_{task}_train_x.npz").exists() and (
        CACHE / f"chronos_{task}_test_x.npz"
    ).exists():
        return cached(task, "chronos")
    if task in ("europe", "neso"):
        tr, te = panels(task, cc.pipeline())
        return tr, te
    import chronos_control as control

    train, test = control.panels(task, cc.pipeline())
    return [(m, h, y) for m, h, _, y in (train, test)]


def gram(s, y):
    obs = targets(y)
    q = np.ascontiguousarray(targets(s).transpose(0, 3, 1, 2))
    q.sort(axis=-1)
    g = grams(q, obs)
    np.testing.assert_allclose(
        g.diagonal(axis1=-2, axis2=-1), crps(q, obs[:, :, None]), atol=1.0e-10, rtol=0.0
    )
    return g, q[:, 0]


def propose(x, power, seed):
    z = list(laws(x, power, seed))
    if power >= 0:
        for path in z:
            checked(path, x, power, False)
    s = np.stack(z, 1)
    np.testing.assert_array_equal(np.sort(s, 2), np.broadcast_to(np.sort(x, 1)[:, None], s.shape))
    return s


def fit(train):
    meta, h, y = train
    terms = []
    for lo in range(0, len(y), 96):
        sl = slice(lo, lo + 96)
        z = propose(h[sl], -np.inf, lo + 413)
        terms.append(gram(z, y[sl])[0])
    A = np.einsum("i,ihjk->hjk", mass(meta), np.concatenate(terms))
    A = A / A[:, 0, 0, None, None]
    peak = A[0]
    other = A[1:].sum(0)
    # The CRPS difference minus its affine part is integrated squared CDF distance.
    # This expression cancels observed outcomes on the simplex.
    dist = peak - peak[0, None, :] - peak[:, 0, None] + peak[0, 0]
    assert np.linalg.eigvalsh(dist).min() > -1.0e-9
    weights = {"history": BASE, "free": solve(other / 2)}
    for key, term in (("score", peak), ("distance", dist)):
        for alpha in LAMBDAS:
            weights[f"{key}_{alpha}"] = solve((other + alpha * term) / (2 + alpha))
    weights["peak_only"] = solve(peak)
    for w in weights.values():
        assert w.min() >= 0 and abs(w.sum() - 1) < 1.0e-9
    return weights


def baseline_weights(task):
    if task in ("europe", "neso"):
        scores = (
            pd.read_csv(EXTENDED / f"{task}_cost.csv").query('period=="full"').set_index("method")
        )
        return [
            scores.loc[key, list(KEY)].to_numpy(float)
            for key in ("free_joint_fit", "protected20_joint_fit")
        ]
    tab = pd.read_csv(PRESERVED / f"{task}_chronos_controls_weights.csv").query(
        'method=="joint_fit"'
    )
    return [tab.loc[b, list(KEY)].to_numpy().ravel() for b in (tab.power < 0, tab.power == 0.2)]


def evaluate(test, weights, exact):
    _, h, y = test
    scores = {name: {} for name in (*weights, "protected")}
    for lo in range(0, len(y), 96):
        sl = slice(lo, lo + 96)
        x = h[sl]
        truth = action(y[sl])
        initial = action(x)
        original = initial.mean(1)
        idx = select(original)
        realised = take(truth, idx)
        for power, W in ((-np.inf, weights), (0.20, {"protected": exact})):
            s = propose(x, power, lo + 1709)
            Q, peak = gram(s, y[sl])
            value = action(s)
            if power >= 0:
                np.testing.assert_array_equal(value, np.broadcast_to(initial[:, None], value.shape))
            mu = value.mean(2)
            X = peak.reshape(len(x), -1)
            order = X.argsort(1)
            gaps = np.diff(np.take_along_axis(X, order, axis=1), axis=1)
            for name, w in W.items():
                derived = np.einsum("j,ihjk,k->ih", w, Q, w)
                forecast = np.einsum("j,ijk->ik", w, mu)
                steps = np.repeat((w - BASE) / peak.shape[-1], peak.shape[-1])
                cdf = np.cumsum(steps[order], axis=1)[:, :-1]
                walk = (gaps * abs(cdf)).sum(1)
                distance = (gaps * cdf**2).sum(1)
                check = np.einsum("j,ijk,k->i", w - BASE, Q[:, 0], w - BASE)
                np.testing.assert_allclose(distance, check, rtol=0.0, atol=1.0e-10)
                if name in ("history", "protected"):
                    np.testing.assert_allclose(walk, 0.0, atol=1.0e-12, rtol=0.0)
                    np.testing.assert_allclose(forecast, original, atol=1.0e-12, rtol=0.0)
                    np.testing.assert_allclose(derived[:, 0], Q[:, 0, 0, 0], atol=1.0e-10, rtol=0.0)
                    forecast = original
                    walk[:] = 0.0
                    distance[:] = 0.0
                    derived[:, 0] = Q[:, 0, 0, 0]
                picked = select(forecast)
                vals = {metric: 100 * derived[:, k] for k, metric in enumerate(NAMES)}
                vals.update(
                    dict(
                        peak_w1=100 * walk,
                        peak_l2_squared=100 * distance,
                        peak_changed=100.0 * (walk > 1.0e-10),
                        changed=100.0 * (picked != idx),
                        strict=100.0 * (take(original, picked) < take(original, idx) - 1.0e-10),
                        change_max=100 * np.abs(forecast - original).max(1),
                        realised=100 * take(truth, picked),
                        gain_vs_initial=100 * (take(truth, picked) - realised),
                    )
                )
                for k, v in vals.items():
                    scores[name].setdefault(k, []).append(v)
    return {
        name: {k: np.concatenate(v) for k, v in record.items()} for name, record in scores.items()
    }


def windows(task):
    return [("full", 0), ("last40", 40)] if task == "neso" else [("full", 0)]


def audit(task, table):
    source = "extended" if task in ("neso", "europe") else "chronos"
    f = PRESERVED / f"{task}_{source}_windows.csv"
    if not f.exists():
        return
    ref = pd.read_csv(f).query(
        'ref=="history" and metric in ("peak","ramp","changed","strict","realised","change_max")'
    )
    got = table.merge(
        ref, on=["method", "ref", "metric"], suffixes=("", "_ref"), validate="one_to_one"
    )
    assert len(got) == len(ref)
    for col in ("mean", "diff", "low", "high"):
        np.testing.assert_allclose(got[col], got[col + "_ref"], atol=1.0e-6, rtol=0.0)


def run(task):
    train, test = inputs(task)
    assert train[0].day.max() + 7 <= test[0].day.min() and train[1].shape[1:] == (28, 168)
    weights = fit(train)
    free, exact = baseline_weights(task)
    drift = abs(free - weights["free"]).max()
    print(task, "training mean/ramp weight check", drift, flush=True)
    np.testing.assert_allclose(free, weights["free"], rtol=0.0, atol=1.0e-6)
    results = evaluate(test, weights, exact)
    rows = []
    method_ids = {
        "free": "direct",
        "protected": "fixed",
        "score_1": "nested",
        "distance_1": "separate",
    }
    reverse = {v: k for k, v in method_ids.items()}
    for period, weeks in windows(task):
        frame = test[0].iloc[-weeks:].copy()
        frame["b"] = (frame.day - frame.day.min()) // 14
        subset = {
            method_ids.get(name, name): {k: v[-weeks:] for k, v in costs.items()}
            for name, costs in results.items()
        }
        out = comparisons(task, frame, subset, 14).replace({"method": reverse, "ref": reverse})
        out["period"] = period
        if period == "full":
            audit(task, out)
        rows.append(out)
    weights["protected"] = exact
    d = pd.concat(rows, ignore_index=True)
    d.to_csv(HERE / f"{task}_paired.csv", index=False)
    pd.DataFrame(
        [
            dict(task=task, method=name, **dict(zip(KEY, w, strict=True)))
            for name, w in weights.items()
        ]
    ).to_csv(HERE / f"{task}_weights.csv", index=False)
    print(
        task,
        d.query(
            'period=="full" and ref=="history" and metric in ("peak","total","ramp","peak_changed","changed","peak_w1")'
        )
        .pivot(index="method", columns="metric", values="mean")
        .round(4)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    configure()
    for task in sys.argv[1:] or TASKS:
        run(task)

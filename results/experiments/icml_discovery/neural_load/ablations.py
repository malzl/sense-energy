"""Refit both objectives on progressively restricted sets of candidate laws."""

from prior import HERE, TASKS, np, panels, pd, sys

# isort: split
import subprocess
from concurrent.futures import ThreadPoolExecutor

import joint_pool
from joint_pool import KEYS, PATS, comparisons, configure, mass, network, solve
from run import compute

FAMILIES = {
    "full": PATS,
    "without_shuffles": tuple(k for k in PATS if k not in ("independent", "blocks")),
    "smooth_only": ("history", "levels", "comonotone", "common", "smooth"),
}
WEEKLY = TASKS[1:]


def fitted(x, x1, gram, m, names):
    # The original network sizes its output from PATS. Change output width
    # only for this call and in this process, then restore the module constant.
    original = joint_pool.PATS
    try:
        joint_pool.PATS = names
        return np.mean([network(x, x1, gram, m, s) for s in (413, 103, 1709)], axis=0)
    finally:
        joint_pool.PATS = original


def fit(task, tr, te, prior="local"):
    a, t, x, Q = compute(tr, True)
    b, z, x1, R = compute(te, False)
    meta = te[0]
    m = mass(tr[0])
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    records = []
    details = []
    for family, names in FAMILIES.items():
        ind = np.array([PATS.index(k) for k in names])
        assert x.shape[1] == 21 + 6 * len(PATS) + 7
        # Drop all summaries calculated on excluded proposals too.
        columns = np.r_[
            np.arange(21),
            np.arange(21, 21 + 6 * len(PATS)).reshape(2, len(PATS), 3)[:, ind, :].flatten(),
            np.arange(x.shape[1] - 7, x.shape[1]),
        ]
        mat = np.take(np.take(Q, ind, axis=2), ind, axis=3) / scale[None, :, None, None]
        gram = np.take(np.take(R, ind, axis=2), ind, axis=3)
        wm = {}
        for name, obj, static in (
            ("direct", mat[:, :3].mean(1), "fixed"),
            ("separate", mat[:, 3:].mean(1), "nested"),
        ):
            wm[name] = fitted(x[:, columns], x1[:, columns], obj, m, names)
            w = solve(np.einsum("i,ijk->jk", m, obj))
            wm[static] = np.broadcast_to(w, (len(meta), len(w)))
        pred = {key: np.einsum("ij,ihjk,ik->ih", w, gram, w) for key, w in wm.items()}
        pred["history"] = gram[:, :, 0, 0]
        scores = {}
        labels = {
            "direct": "adaptive",
            "separate": "energy_variogram_fit",
            "fixed": "static",
            "nested": "static_energy_variogram",
        }
        for key, p in pred.items():
            scores[key] = {
                metric: 100 * p[:, k] for k, metric in enumerate(KEYS + ("energy", "variogram"))
            }
            scores[key]["scaled_mean"] = (p[:, :3] / scale[None, :3]).mean(1)
            scores[key]["energy_variogram_mean"] = (p[:, 3:] / scale[None, 3:]).mean(1)
        result = comparisons(task, meta, scores, 14).replace({"method": labels, "ref": labels})
        result["prior"] = prior
        result["family"] = family
        result["ratio"] = result["mean"] / result["ref_mean"]
        result["skill"] = 100 * (1 - result.ratio)
        if family == "full" and prior == "local":
            check = pd.read_csv(HERE / (task + "_paired.csv"))
            for method in ("adaptive", "energy_variogram_fit"):
                a0 = check[(check.method == method) & (check.ref == "history")].set_index("metric")
                a1 = result[(result.method == method) & (result.ref == "history")].set_index(
                    "metric"
                )
                target = a1.index
                np.testing.assert_allclose(
                    a0.loc[target, "mean"], a1["mean"], atol=1.0e-7, rtol=0.0
                )
        records.append(result)
        for key, w in wm.items():
            means = w.mean(0)
            details.append(
                dict(
                    task=task,
                    prior=prior,
                    family=family,
                    method=labels[key],
                    **{name: value for name, value in zip(names, means, strict=True)},
                )
            )
    df = pd.concat(records, ignore_index=True)
    tag = task + "_" + prior
    df.to_csv(HERE / (tag + "_ablation.csv"), index=False)
    pd.DataFrame(details).fillna(0.0).to_csv(HERE / (tag + "_weights.csv"), index=False)
    print(
        tag,
        df.query("method=='adaptive' and ref=='energy_variogram_fit'")
        .pivot(index="family", columns="metric", values="skill")
        .round(3)
        .to_string(),
        flush=True,
    )


def summarize(prior):
    df = pd.concat(
        [pd.read_csv(HERE / (task + "_" + prior + "_ablation.csv")) for task in WEEKLY],
        ignore_index=True,
    )
    assert not df.duplicated(["task", "method", "ref", "metric", "family"]).any()
    assert (df.ratio > 0.0).all()
    rows = []
    for (family, method, ref, metric), g in df.groupby(["family", "method", "ref", "metric"]):
        ratio = g.ratio.to_numpy()
        assert len(ratio) == 5
        logs = np.log(ratio)
        loo = np.exp((logs.sum() - logs) / 4)
        rows.append(
            dict(
                prior=prior,
                family=family,
                method=method,
                ref=ref,
                metric=metric,
                median_ratio=np.median(ratio),
                geometric_ratio=np.exp(logs.mean()),
                trimmed_ratio=np.sort(ratio)[1:-1].mean(),
                mean_ratio=ratio.mean(),
                median_skill=100 * (1 - np.median(ratio)),
                geometric_skill=100 * (1 - np.exp(logs.mean())),
                min_leave_one_out_skill=100 * (1 - loo.max()),
                max_leave_one_out_skill=100 * (1 - loo.min()),
                tasks_better=(ratio < 1.0).sum(),
                tasks_interval_clear=(g.high < 0.0).sum(),
                series_better=g.negative.sum(),
                all_series=g.series.sum(),
            )
        )
    tab = pd.DataFrame(rows)
    tab.to_csv(HERE / (prior + "_robust.csv"), index=False)
    df.to_csv(HERE / (prior + "_weekly.csv"), index=False)
    print(
        tab.query(
            "method=='adaptive' and ref=='energy_variogram_fit' and metric in ('scaled_mean','ramp')"
        )
        .round(3)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        configure()
        fit(sys.argv[1], *panels(sys.argv[1]))
    else:

        def worker(task):
            subprocess.run([sys.executable, "-Bu", __file__, task], check=True)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(worker, WEEKLY))
        summarize("local")

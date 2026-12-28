"""Neural quantile prior with dependence trained on forecasts of unseen dates."""

from prior import HERE, LOCAL, TASKS, np, panels, pd, sys

# isort: split
import subprocess
from concurrent.futures import ThreadPoolExecutor

from joint_pool import (
    KEYS,
    PATS,
    candidates,
    comparisons,
    configure,
    crps,
    grams,
    mass,
    network,
    solve,
    targets,
)
from probes import energy
from scalar import benchmark
from variogram import variogram


def compute(panel, train):
    meta, h, old, y = panel
    rng = np.random.default_rng(413 if train else 1709)
    blocks = []
    for i in range(0, len(y), 96):
        sl = slice(i, i + 96)
        z = np.stack(list(candidates(h[sl], old[sl], rng)), axis=1)
        if i == 0:
            np.testing.assert_array_equal(
                np.sort(z, 2), np.broadcast_to(np.sort(h[sl], 1)[:, None], z.shape)
            )
        # The same covariates and proper scoring rules as the original daily comparison.
        t = targets(y[sl])
        a = np.ascontiguousarray(targets(z).transpose(0, 3, 1, 2))
        a.sort(axis=-1)
        avg = h[sl].mean(1)
        std = h[sl].std(1)
        feat = [targets(avg), targets(std), np.column_stack([std.mean(1), std.min(1), avg.min(1)])]
        for x in (h[sl], old[sl]):
            f = targets(x)
            feat.extend((f.mean(1), f.std(1)))
        feat.extend((a.mean(-1).reshape(len(t), -1), a.std(-1).reshape(len(t), -1)))
        Q = grams(a, t)
        np.testing.assert_allclose(
            Q.diagonal(axis1=-2, axis2=-1), crps(a, t[:, :, None]), atol=1.0e-10, rtol=0.0
        )
        extra = [energy(z, y[sl]), variogram(z, y[sl])]
        blocks.append(
            (a, t, np.column_stack(feat), np.concatenate([Q, np.stack(extra, axis=1)], 1))
        )
    a, t, x, Q = [np.concatenate(z) for z in zip(*blocks, strict=True)]
    x = np.column_stack([np.log1p(x), np.eye(7)[meta.week.to_numpy()]])
    return a, t, x, Q


def run(task):
    configure()
    tr, te = panels(task)
    print(task, "periods checked", len(tr[0]), len(te[0]), flush=True)
    a, t, x, Q = compute(tr, True)
    b, z, x1, R = compute(te, False)
    m = mass(tr[0])
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    norm = Q / scale[None, :, None, None]
    objective = norm[:, :3].mean(1)
    global_w = solve(np.einsum("i,ijk->jk", m, objective))

    def fit(obj):
        return np.mean([network(x, x1, obj, m, seed) for seed in (413, 103, 1709)], axis=0)

    weights = {
        "direct": fit(objective),
        "fixed": np.broadcast_to(global_w, (len(z), len(PATS))),
        "separate": fit(norm[:, 3:].mean(1)),
        "nested": fit(norm[:, -1]),
        "alternative": fit(norm[:, 3]),
        "combined": fit(0.5 * (objective + norm[:, 3])),
    }
    pred = {name: np.einsum("ij,ihjk,ik->ih", w, R, w) for name, w in weights.items()}
    for j, key in enumerate(PATS):
        pred[key] = R[:, :, j, j]
    pred.update(benchmark(x, x1, a[:, :, 0], t, b[:, :, 0], z, scale[:3], m, crps))
    pred["rank_choice"] = pred.pop("rank_net")
    # Compare predictive margins against the underlying empirical forecast.
    meta, h, old, y = te
    ref = (
        np.load(LOCAL / "electricity/test/daily.npy", mmap_mode="r")
        if task == "electricity"
        else old
    )
    pred["hindsight"] = crps(targets(ref).transpose(0, 2, 1), z)
    scores = {}
    for name, p in pred.items():
        scores[name] = {
            metric: 100 * p[:, k]
            for k, metric in enumerate((KEYS + ("energy", "variogram"))[: p.shape[1]])
        }
        scores[name]["scaled_mean"] = (p[:, :3] / scale[None, :3]).mean(1)
        if p.shape[1] == 5:
            scores[name]["energy_variogram_mean"] = (p[:, 3:] / scale[None, 3:]).mean(1)
    for name, p in (("history", h), ("hindsight", ref)):
        marginal = 100 * crps(p.transpose(0, 2, 1), y).mean(1)
        scores[name]["marginal"] = marginal
        if name == "history":
            scores["direct"]["marginal"] = marginal
    names = {
        "direct": "adaptive",
        "alternative": "energy_fit",
        "nested": "variogram_fit",
        "separate": "energy_variogram_fit",
        "fixed": "pool",
        "hindsight": "empirical_prior",
        "rank_choice": "rank_net",
    }
    out = comparisons(task, meta, scores, 14).replace({"method": names, "ref": names})
    out["skill"] = 100 * (1 - out["mean"] / out["ref_mean"])
    assert np.isfinite(out[["mean", "ref_mean", "diff", "low", "high"]].to_numpy()).all()
    out.to_csv(HERE / (task + "_paired.csv"), index=False)
    print(
        task,
        out.query(
            'ref=="history" and method in ("adaptive","pool","energy_fit","variogram_fit","energy_variogram_fit","rank_net","empirical_prior")'
        )
        .pivot(index="method", columns="metric", values="skill")
        .round(3)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(sys.argv[1])
    else:

        def worker(task):
            subprocess.run([sys.executable, "-Bu", __file__, task], check=True)

        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(worker, TASKS))
        for kind in ("chronology", "paired"):
            df = pd.concat(
                [pd.read_csv(HERE / (task + "_" + kind + ".csv")) for task in TASKS],
                ignore_index=True,
            )
            df.to_csv(HERE / (kind + ".csv"), index=False)

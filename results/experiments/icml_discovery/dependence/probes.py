"""Held-out functionals and proper multivariate energy scores of the same forecast."""

from joint_pool import (
    HERE,
    KEYS,
    TASKS,
    ThreadPoolExecutor,
    candidates,
    comparisons,
    configure,
    crps,
    grams,
    inputs,
    load,
    mass,
    network,
    np,
    pd,
    solve,
    subprocess,
    sys,
    targets,
)
from scipy.spatial.distance import pdist, squareform

NAMES = ("minimum", "range", "peak_2h", "ramp_2h", "rms_ramp", "energy")


def probe(y):
    # All functionals exclude the gap between midnight and the previous day.
    h = y.shape[-1] // 12
    a = np.cumsum(y, axis=-1)
    acc = (a[..., h - 1 :] - np.concatenate([np.zeros_like(a[..., :1]), a[..., :-h]], axis=-1)) / h
    return np.stack(
        (
            y.min(-1),
            np.ptp(y, axis=-1),
            acc.max(-1),
            np.abs(y[..., h:] - y[..., :-h]).max(-1),
            np.sqrt(np.mean(np.diff(y, axis=-1) ** 2, axis=-1)),
        ),
        axis=-1,
    )


def energy(rows, obs):
    # Euclidean norm divided by sqrt(T) to keep units comparable across native horizons.
    n, k, m, t = rows.shape
    out = np.empty((n, k, k))
    for i in range(n):
        x = rows[i].reshape(k * m, t)
        first = np.sqrt(((x - obs[i]) ** 2).sum(1)).reshape(k, m).mean(1)
        cross = squareform(pdist(x, "euclidean")).reshape(k, m, k, m).mean(axis=(1, 3))
        out[i] = 0.5 * (first[:, None] + first[None, :] - cross) / np.sqrt(t)
        if i == 0:
            delta = np.sqrt(((rows[i, 0, :, None, :] - rows[i, 0, None, :, :]) ** 2).mean(-1))
            independent = np.sqrt(((rows[i, 0] - obs[i]) ** 2).mean(-1)).mean() - 0.5 * delta.mean()
            np.testing.assert_allclose(out[i, 0, 0], independent, atol=1.0e-10, rtol=0.0)
    return out


def assess(task, b, with_variogram=False):
    hist, alt, y = (load(task, "test", key) for key in ("daily", "alt", "y"))
    rng = np.random.default_rng(1709)
    blocks = []
    for start in range(0, len(hist), 256):
        sl = slice(start, start + 256)
        rows = np.stack(list(candidates(hist[sl], alt[sl], rng)), axis=1)
        # Confirm identical forecasts are used to evaluate the new quantities.
        np.testing.assert_array_equal(np.sort(targets(rows).transpose(0, 3, 1, 2), axis=-1), b[sl])
        a = np.ascontiguousarray(probe(rows).transpose(0, 3, 1, 2))
        a.sort(axis=-1)
        z = probe(y[sl])
        Q = grams(a, z)
        np.testing.assert_allclose(
            Q.diagonal(axis1=-2, axis2=-1), crps(a, z[:, :, None]), atol=1.0e-10, rtol=0.0
        )
        extra = energy(rows, y[sl])
        terms = [Q, extra[:, None]]
        if with_variogram:
            from variogram import variogram

            terms.append(variogram(rows, y[sl])[:, None])
        blocks.append(np.concatenate(terms, axis=1))
    return np.concatenate(blocks)


def run(task):
    configure()
    train, test, a, t, x, Q, b, z, x1, R = inputs(task)
    m = mass(train)
    G = np.einsum("i,ihjk->hjk", m, Q)
    scale = G[:, 0, 0]
    gram = Q / scale[None, :, None, None]
    ag = (G / scale[:, None, None]).mean(0)
    wk = solve(ag)

    def learn(mat):
        return np.mean([network(x, x1, mat, m, seed) for seed in (413, 103, 1709)], axis=0)

    w = learn(gram.mean(1))
    # Withhold each functional from training, score its induced distribution.
    # Inputs still include summaries of all proposals, which do not use labels.
    leave = np.stack([learn(np.delete(gram, j, axis=1).mean(1)) for j in range(len(KEYS))], axis=1)
    X = assess(task, b)
    all_q = np.concatenate([R, X], axis=1)
    scores = {}
    for name, val in (
        ("history", all_q[:, :, 0, 0]),
        ("fixed", np.einsum("j,ihjk,k->ih", wk, all_q, wk)),
        ("direct", np.einsum("ij,ihjk,ik->ih", w, all_q, w)),
        ("leave_one_out", np.einsum("ihj,ihjk,ihk->ih", leave, R, leave)),
    ):
        scores[name] = {
            metric: 100 * val[:, j] for j, metric in enumerate((KEYS + NAMES)[: val.shape[1]])
        }
    tab = comparisons(task, test, scores, 14).replace(
        {
            "method": {"direct": "adaptive", "fixed": "pool"},
            "ref": {"direct": "adaptive", "fixed": "pool"},
        }
    )
    tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"])
    check = tab.query('ref=="history" and method=="adaptive"').head(3).reset_index(drop=True)
    ref = (
        pd.read_csv(HERE / (task + "_dependence.csv"))
        .query('ref=="history" and method=="adaptive"')
        .head(3)
        .reset_index(drop=True)
    )
    np.testing.assert_allclose(check["mean"], ref["mean"], atol=1.0e-9, rtol=0.0)
    tab.to_csv(HERE / (task + "_probes.csv"), index=False)
    print(
        task,
        tab.query('ref=="history" and method in ("adaptive","leave_one_out")')[
            ["method", "metric", "skill", "diff", "low", "high", "negative"]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(sys.argv[1])
    else:

        def worker(task):
            subprocess.run([sys.executable, "-Bu", __file__, task], check=True)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(worker, TASKS))

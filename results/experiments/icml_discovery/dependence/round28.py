"""Diagnostic 28-vector approximation of the learned discrete mixture.

Use systematic sampling with random member order inside each component, then
restore original marginals by rank. This changes dependence, so it tests a
lossy approximation rather than exactly representing the learned distribution.
"""

from joint_pool import (
    HERE,
    KEYS,
    TASKS,
    ThreadPoolExecutor,
    candidates,
    comparisons,
    configure,
    crps,
    gather,
    inputs,
    load,
    mass,
    network,
    np,
    pd,
    ranks,
    solve,
    subprocess,
    sys,
    targets,
)
from probes import energy


def compressed(paths, w, rng):
    n, k, m, t = paths.shape
    ordered = np.arange(m)[None, :]
    # Randomly shifted systematic counts approximate all nine weights to within 1/28.
    positions = (ordered + rng.random((n, 1))) / m
    law = (positions[:, :, None] >= w.cumsum(axis=-1)[:, None, :]).sum(-1)
    # No replacement among the 28 ensemble members of an individual component.
    perm = rng.permuted(np.broadcast_to(ordered, (n, k, m)), axis=2)
    ii = np.arange(n)[:, None]
    sample = paths[ii, law, perm[ii, law, ordered]]
    forecast = gather(np.sort(paths[:, 0], axis=1), ranks(sample))
    np.testing.assert_array_equal(np.sort(forecast, axis=1), np.sort(paths[:, 0], axis=1))
    return forecast


def run(task):
    configure()
    train, test, a, t, x, Q, b, z, x1, R = inputs(task)
    m = mass(train)
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    mat = (Q / scale[None, :, None, None]).mean(1)
    static = solve(np.einsum("i,ijk->jk", m, mat))
    w = np.mean([network(x, x1, mat, m, seed) for seed in (413, 103, 1709)], axis=0)
    weights = {"fixed": np.broadcast_to(static, w.shape), "direct": w}
    hist, alt, y = (load(task, "test", key) for key in ("daily", "alt", "y"))
    rng = np.random.default_rng(1709)
    streams = [np.random.default_rng(i) for i in (545, 902, 1505)]
    out = {name: [] for name in ("history", "fixed", "direct")}
    for start in range(0, len(hist), 256):
        sl = slice(start, start + 256)
        rows = np.stack(list(candidates(hist[sl], alt[sl], rng)), axis=1)

        def values(v, sl=sl):
            s = crps(targets(v).transpose(0, 2, 1), z[sl])
            e = energy(v[:, None], y[sl])[:, 0, 0]
            return np.column_stack((s, e))

        out["history"].append(values(hist[sl]))
        for name, wt in weights.items():
            forecasts = [values(compressed(rows, wt[sl], stream)) for stream in streams]
            out[name].append(np.mean(forecasts, axis=0))
    scores = {}
    for name, parts in out.items():
        pred = np.concatenate(parts)
        scores[name] = {metric: 100 * pred[:, j] for j, metric in enumerate(KEYS + ("energy",))}
        scores[name]["scaled_mean"] = (pred[:, : len(KEYS)] / scale).mean(1)
    tab = comparisons(task, test, scores, 14).replace(
        {
            "method": {"direct": "adaptive28", "fixed": "pool28"},
            "ref": {"direct": "adaptive28", "fixed": "pool28"},
        }
    )
    tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"])
    check = tab.query(
        'ref=="history" and method=="history" and metric in ("peak","total","ramp","energy")'
    ).reset_index(drop=True)
    ref = (
        pd.read_csv(HERE / (task + "_probes.csv"))
        .query(
            'ref=="history" and method=="history" and metric in ("peak","total","ramp","energy")'
        )
        .reset_index(drop=True)
    )
    np.testing.assert_allclose(check["mean"], ref["mean"], atol=1.0e-9, rtol=0.0)
    tab.to_csv(HERE / (task + "_round28.csv"), index=False)
    print(
        task,
        tab.query('ref=="history"')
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

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(worker, TASKS[:3]))

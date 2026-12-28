"""Fit the same dependence model by different objectives without a change in inputs."""

from joint_pool import (
    HERE,
    KEYS,
    TASKS,
    ThreadPoolExecutor,
    candidates,
    comparisons,
    configure,
    fit_indices,
    inputs,
    load,
    mass,
    network,
    np,
    pd,
    subprocess,
    sys,
    targets,
)
from probes import NAMES, assess, energy
from variogram import variogram


def run(task):
    configure()
    train, test, a, t, x, Q, b, z, x1, R = inputs(task)
    hist = load(task, "train", "daily")
    alt = load(task, "train", "alt")
    y = load(task, "train", "y")
    rng = np.random.default_rng(413)
    assert len(train) == len(y) - (64 if task == "electricity" else 63 if task == "redset" else 0)
    # fit_indices is not necessarily a prefix on the two public half-hour panels.
    from joint_pool import LOCAL

    meta = pd.read_csv(LOCAL / task / "train/index.csv")
    allowed = fit_indices(task, meta)
    energies = []
    vs = []
    for start in range(0, len(allowed), 256):
        sl = slice(start, start + 256)
        ix = allowed[sl]
        rows = np.stack(list(candidates(hist[ix], alt[ix], rng)), axis=1)
        np.testing.assert_array_equal(np.sort(targets(rows).transpose(0, 3, 1, 2), axis=-1), a[sl])
        energies.append(energy(rows, y[ix]))
        vs.append(variogram(rows, y[ix]))
    G = np.concatenate(energies)
    V = np.concatenate(vs)
    m = mass(train)
    vscale = np.einsum("i,i->", m, V[:, 0, 0])
    assert vscale > 0
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    joint = np.einsum("i,i->", m, G[:, 0, 0])
    normalized = Q / scale[None, :, None, None]
    objectives = {
        "direct": normalized.mean(1),
        "fixed": G / joint,
        "nested": V / vscale,
        "separate": 0.5 * (G / joint + V / vscale),
        "combined": 0.5 * (G / joint + normalized.mean(1)),
    }
    functions = np.concatenate([R, assess(task, b, with_variogram=True)], axis=1)

    def learnt(mat):
        return np.mean([network(x, x1, mat, m, seed) for seed in (413, 103, 1709)], axis=0)

    scores = {}
    weights = {"history": np.eye(functions.shape[-1])[0][None, :].repeat(len(test), axis=0)}
    weights.update({key: learnt(mat) for key, mat in objectives.items()})
    for name, w in weights.items():
        pred = np.einsum("ij,ihjk,ik->ih", w, functions, w)
        scores[name] = {
            metric: 100 * pred[:, j] for j, metric in enumerate(KEYS + NAMES + ("variogram",))
        }
        scores[name]["energy_variogram_mean"] = 0.5 * (pred[:, -2] / joint + pred[:, -1] / vscale)
        scores[name]["scaled_mean"] = (pred[:, : len(KEYS)] / scale).mean(1)
    separate = []
    for j in range(len(KEYS)):
        w = learnt(normalized[:, j])
        separate.append(np.einsum("ij,ijk,ik->i", w, functions[:, j], w))
    scores["individually_fitted"] = {
        key: 100 * pred for key, pred in zip(KEYS, separate, strict=True)
    }
    scores["individually_fitted"]["scaled_mean"] = (np.column_stack(separate) / scale).mean(1)
    tab = comparisons(task, test, scores, 14).replace(
        {
            "method": {
                "direct": "adaptive",
                "fixed": "energy_fit",
                "nested": "variogram_fit",
                "separate": "energy_variogram_fit",
            },
            "ref": {
                "direct": "adaptive",
                "fixed": "energy_fit",
                "nested": "variogram_fit",
                "separate": "energy_variogram_fit",
            },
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
    tab.to_csv(HERE / (task + "_objectives.csv"), index=False)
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

        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(worker, TASKS))

"""Chronological selection of conventional and Gaussian dependence controls."""

from joint_pool import (
    HERE,
    KEYS,
    PATS,
    TASKS,
    ThreadPoolExecutor,
    Z,
    candidates,
    comparisons,
    configure,
    crps,
    fit_indices,
    gather,
    inputs,
    load,
    mass,
    ndtri,
    network,
    np,
    pd,
    ranks,
    split,
    subprocess,
    sys,
    targets,
)
from probes import NAMES, assess, energy, probe
from scipy.spatial.distance import cdist

GAUSSIAN = {
    f"gauss_{c}_{int(100 * q)}": (c, q) for c in ("raw", "centered") for q in (0.0, 0.5, 1.0)
}
ANALOGUES = ("analog_level", "analog_residual")
LABELS = PATS + ANALOGUES + tuple(GAUSSIAN)


def shape(h, meta):
    med = np.median(h, axis=1)
    return np.column_stack(
        (
            np.log1p(med),
            np.log1p(h.std(1)),
            (meta.week.to_numpy() >= 5).astype(float),
            np.eye(7)[meta.week.to_numpy()] * 0.3,
        )
    )


def prior(task, idx, meta):
    h = load(task, "train", "daily")[idx]
    y = load(task, "train", "y")[idx]
    # Midranks handle atoms and 1/2 pseudocount avoids infinite normal scores.
    pit = ((h < y[:, None, :]).sum(1) + 0.5 * (h == y[:, None, :]).sum(1) + 0.5) / (h.shape[1] + 1)
    errors = ndtri(pit)
    return shape(h, meta), y, errors


def cov(z, center):
    if center:
        z = z - z.mean(0)
    return z.T @ z / len(z)


def correlation(source, center):
    x, y, z = source

    def norm(a):
        s = np.diag(a).clip(1.0e-6) ** 0.5
        a = a / s[:, None] / s
        np.fill_diagonal(a, 1.0)
        return a

    def factors(meta, ids):
        glob = norm(cov(z, center))
        out = {}
        for j in np.unique(ids):
            ix = meta.j.to_numpy() == j
            if ix.sum() < 2:
                reg = glob
            else:
                w = ix.sum() / (ix.sum() + 28.0)
                reg = w * norm(cov(z[ix], center)) + (1 - w) * glob
            out[j] = np.linalg.cholesky(reg + np.eye(len(glob)) * 1.0e-6).T
        return out

    return factors


def analogues(meta, src, tgt, old, query):
    # Up to 84 prior forecasts closest in median, spread and weekday.
    # Fall back to the full earlier panel for series with fewer than 28 labels.
    donors = np.empty((len(tgt), 84), dtype=int)
    for j in np.unique(tgt.j):
        match = np.flatnonzero(meta.j.to_numpy() == j)
        if len(match) < 28:
            match = np.arange(len(meta))
        dest = tgt.j.to_numpy() == j
        n = min(len(match), 84)
        order = cdist(query[dest], old[match]).argsort(1)[:, :n]
        donors[dest] = match[order[:, np.arange(84) % n]]
    return donors


def extra(task, source, meta, part, tgt, idx, names, seed):
    h = load(task, part, "daily")[idx]
    y = load(task, part, "y")[idx]
    t = targets(y)
    if part == "test":
        t = np.column_stack([t, probe(y)])
    x, v, e = source
    factors = {k: correlation(source, k == "centered")(meta, tgt.j) for k in ("raw", "centered")}
    donors = analogues(meta, source, tgt, x, shape(h, tgt))
    out = {name: [] for name in names}
    rng = np.random.default_rng(seed)
    for i in range(0, len(h), 64):
        sl = slice(i, i + 64)
        hist = h[sl]
        values = np.sort(hist, axis=1)
        n, m, r = hist.shape
        ranked = Z[ranks(hist)] / Z.std() / np.sqrt(m)
        noise1 = rng.normal(size=(n, 9 * m, r))
        noise2 = rng.normal(size=(n, 9 * m, m)) @ ranked
        days = np.broadcast_to(donors[sl, None, :], (n, 9, 84))
        draws = rng.permuted(days, axis=-1)[:, :, :m].reshape(n, -1)

        def record(name, z, values=values, m=m, r=r, n=n, i=i, sl=sl):
            a = gather(values.repeat(9, axis=0), ranks(z.reshape(-1, m, r))).reshape(n, -1, r)
            if i == 0:
                np.testing.assert_array_equal(
                    np.sort(a.reshape(-1, m, r), axis=1), values.repeat(9, axis=0)
                )
            f = targets(a)
            if part == "test":
                f = np.concatenate([f, probe(a)], axis=-1)
            scores = crps(f.transpose(0, 2, 1), t[sl])
            if part == "test":
                es = energy(a[:, None], y[sl])[:, 0, 0]
                scores = np.column_stack([scores, es])
            out[name].append(scores)

        for k in ("raw", "centered"):
            f = np.stack([factors[k][j] for j in tgt.j.to_numpy()[sl]])
            gaussian = noise1 @ f
            for name, (c, q) in GAUSSIAN.items():
                if c == k and name in names:
                    record(name, np.sqrt(1.0 - q) * gaussian + np.sqrt(q) * noise2)
        for name, y0 in zip(ANALOGUES, (v, e), strict=True):
            if name in names:
                record(name, y0[draws])
    return {key: np.concatenate(vals) for key, vals in out.items()}


def choose(task):
    meta, fit, va = split(task)
    hist = load(task, "train", "daily")
    alt = load(task, "train", "alt")
    y = load(task, "train", "y")
    scaled = crps(targets(hist[fit]).transpose(0, 2, 1), targets(y[fit]))
    scale = mass(meta.iloc[fit]) @ scaled
    ref = targets(y[va])
    vals = {}
    rng = np.random.default_rng(2027)
    for name, p in zip(PATS, candidates(hist[va], alt[va], rng), strict=True):
        vals[name] = crps(targets(p).transpose(0, 2, 1), ref)
    vals.update(
        extra(
            task,
            prior(task, fit, meta.iloc[fit]),
            meta.iloc[fit],
            "train",
            meta.iloc[va],
            va,
            ANALOGUES + tuple(GAUSSIAN),
            991,
        )
    )
    rows = []
    for name, v in vals.items():
        avg = mass(meta.iloc[va]) @ v
        rows.append(
            dict(
                task=task,
                method=name,
                score=(avg / scale).mean(),
                fit=len(fit),
                validation=len(va),
                **dict(zip(KEYS, 100 * avg, strict=True)),
            )
        )
    tab = pd.DataFrame(rows)

    def best(family):
        x = tab[tab.method.isin(family)]
        return x.loc[x.score.idxmin(), "method"]

    chosen = {
        "expert": best(PATS),
        "analogue": best(ANALOGUES),
        "gaussian_fit": best(GAUSSIAN),
        "overall": best(LABELS),
    }
    for k, name in chosen.items():
        tab[k] = tab.method == name
    tab.to_csv(HERE / (task + "_classical_validation.csv"), index=False)
    print(task, chosen, flush=True)
    return chosen


def run(task):
    configure()
    chosen = choose(task)
    meta, _, _ = split(task)
    ix = fit_indices(task, meta)
    train, test, a, t, x, Q, b, z, x1, R = inputs(task)
    m = mass(train)
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    mat = (Q / scale[None, :, None, None]).mean(1)
    weights = np.mean([network(x, x1, mat, m, seed) for seed in (413, 103, 1709)], axis=0)
    full = np.concatenate([R, assess(task, b)], axis=1)
    base = {name: full[:, :, i, i] for i, name in enumerate(PATS)}
    base.update(
        extra(
            task,
            prior(task, ix, train),
            train,
            "test",
            test,
            np.arange(len(test)),
            [chosen["analogue"], chosen["gaussian_fit"]],
            1687,
        )
    )
    pred = {
        "history": base["history"],
        "adaptive": np.einsum("ij,ihjk,ik->ih", weights, full, weights),
    }
    pred.update({name: base[method] for name, method in chosen.items()})
    labels = {
        "adaptive": "direct",
        "expert": "alternative",
        "gaussian_fit": "nested",
        "analogue": "separate",
        "overall": "fixed",
    }
    back = {v: k for k, v in labels.items()}
    scores = {}
    for name, vals in pred.items():
        s = {metric: 100 * vals[:, j] for j, metric in enumerate(KEYS + NAMES)}
        s["scaled_mean"] = (vals[:, :3] / scale).mean(1)
        scores[labels.get(name, name)] = s
    tab = comparisons(task, test, scores, 14).replace({"method": back, "ref": back})
    tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"])
    check = tab.query('ref=="history" and method=="adaptive"').head(3).reset_index(drop=True)
    ref = (
        pd.read_csv(HERE / (task + "_dependence.csv"))
        .query('ref=="history" and method=="adaptive"')
        .head(3)
        .reset_index(drop=True)
    )
    np.testing.assert_allclose(check["mean"], ref["mean"], atol=1.0e-9, rtol=0.0)
    tab.to_csv(HERE / (task + "_classical.csv"), index=False)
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

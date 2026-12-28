"""Chronological selection and direct ramp controls on the identical weekly windows."""

from prior import HERE, gather, np, panels, pd, ranks, sys, torch

# isort: split
import subprocess
from concurrent.futures import ThreadPoolExecutor

from ablations import FAMILIES, WEEKLY, fitted
from chronos_control import panels as foundation
from chronos_control import pipeline
from classical import analogues, correlation, shape
from joint_pool import (
    PATS,
    Z,
    candidates,
    comparisons,
    configure,
    crps,
    grams,
    mass,
    ndtri,
    solve,
    targets,
)
from scalar import benchmark

SMOOTH = FAMILIES["smooth_only"]
GAUSS = {
    f"gauss_{c}_{int(100 * q)}": (c, q)
    for c in ("raw", "centered")
    for q in (0.0, 0.5, 1.0)
    if c == "raw" or q < 1
}
ANALOGUES = ("analog_level", "analog_residual")
SCALAR = ("rank_cal", "rank_net", "affine_net")


def design(panel, train):
    """Match run.compute batch size, random streams and features exactly."""
    meta, h, old, y = panel
    rng = np.random.default_rng(413 if train else 1709)
    blocks = []
    for i in range(0, len(y), 96):
        sl = slice(i, i + 96)
        z = np.stack(list(candidates(h[sl], old[sl], rng)), axis=1)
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
        blocks.append((a, t, np.column_stack(feat), Q))
    a, t, x, Q = [np.concatenate(z) for z in zip(*blocks, strict=True)]
    x = np.column_stack([np.log1p(x), np.eye(7)[meta.week.to_numpy()]])
    ind = np.array([PATS.index(k) for k in SMOOTH])
    columns = np.r_[
        np.arange(21),
        np.arange(21, 21 + 6 * len(PATS)).reshape(2, len(PATS), 3)[:, ind, :].flatten(),
        np.arange(x.shape[1] - 7, x.shape[1]),
    ]
    scores = {name: Q[:, 2, i, i] for i, name in enumerate(PATS)}
    return a[:, :, 0], t, x[:, columns], np.take(np.take(Q, ind, axis=2), ind, axis=3), scores


def subset(panel, idx):
    m, h, old, y = panel
    return m.iloc[idx].reset_index(drop=True), h[idx], old[idx], y[idx]


def extra(train, test, names, seed):
    """252-member Gaussian and analogue ensembles, exact prescribed hourly margins."""
    m0, h0, _, y0 = train
    meta, h, _, y = test
    z = targets(y)[:, 2]
    pit = ((h0 < y0[:, None, :]).sum(1) + 0.5 * (h0 == y0[:, None, :]).sum(1) + 0.5) / (
        h0.shape[1] + 1
    )
    src = shape(h0, m0), y0, ndtri(pit)
    factors = {
        name: correlation(src, name == "centered")(m0, meta.j) for name in ("raw", "centered")
    }
    donors = analogues(m0, src, meta, src[0], shape(h, meta))
    rng = np.random.default_rng(seed)
    out = {name: [] for name in names}
    for i in range(0, len(h), 32):
        sl = slice(i, i + 32)
        v = h[sl]
        values = np.sort(v, axis=1).repeat(9, axis=0)
        n, k, t = v.shape
        ranked = Z[ranks(v)] / Z.std() / np.sqrt(k)
        noise1 = rng.normal(size=(n, 9 * k, t))
        noise2 = rng.normal(size=(n, 9 * k, k)) @ ranked
        days = np.broadcast_to(donors[sl, None, :], (n, 9, 84))
        draws = rng.permuted(days, axis=-1)[:, :, :k].reshape(n, -1)

        def record(name, r, values=values, n=n, k=k, t=t, sl=sl, i=i):
            a = gather(values, ranks(r.reshape(-1, k, t)))
            if i == 0:
                np.testing.assert_array_equal(np.sort(a, axis=1), values)
            ramp = np.abs(np.diff(a, axis=-1)).max(-1).reshape(n, -1)
            out[name].append(crps(ramp, z[sl]))

        for center in ("raw", "centered"):
            f = np.stack([factors[center][j] for j in meta.j.to_numpy()[sl]])
            gaussian = noise1 @ f
            for name, (c, q) in GAUSS.items():
                if c == center and name in names:
                    record(name, np.sqrt(1.0 - q) * gaussian + np.sqrt(q) * noise2)
        for name, val in zip(ANALOGUES, src[1:], strict=True):
            if name in names:
                record(name, val[draws])
    return {name: np.concatenate(v) for name, v in out.items()}


def direct(train, heldout, m):
    a, t, x, Q, *_ = train
    b, z, x1, *_ = heldout
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    scores = benchmark(x, x1, a[:, 2:3], t[:, 2:3], b[:, 2:3], z[:, 2:3], scale[2:3], m, crps)
    return {name: val[:, 0] for name, val in scores.items()}


def run(task, prior, train, test):
    a, t, x, Q, vs = design(train, True)
    b, z, x1, R, scores = design(test, False)
    meta = train[0]
    starts = np.unique(meta.day)
    first = starts[4 * len(starts) // 5]
    fit = np.flatnonzero(meta.day.to_numpy() + 7 <= first)
    valid = np.flatnonzero(meta.day.to_numpy() >= first)
    assert meta.day.iloc[fit].max() + 7 <= meta.day.iloc[valid].min()
    assert meta.day.max() + 7 <= test[0].day.min()
    m = mass(meta)
    val = {name: v[valid] for name, v in vs.items()}
    val.update(extra(subset(train, fit), subset(train, valid), tuple(GAUSS) + ANALOGUES, 2027))
    val.update(
        direct(
            (a[fit], t[fit], x[fit], Q[fit]), (a[valid], t[valid], x[valid]), mass(meta.iloc[fit])
        )
    )
    tab = pd.DataFrame(
        [
            dict(
                task=task,
                prior=prior,
                method=name,
                score=100 * mass(meta.iloc[valid]) @ v,
                fit=len(fit),
                validation=len(valid),
                fit_origin_days=meta.day.iloc[fit].nunique(),
                validation_origin_days=meta.day.iloc[valid].nunique(),
                gap_days=meta.day.iloc[valid].min() - meta.day.iloc[fit].max() - 7,
            )
            for name, v in val.items()
        ]
    )

    def best(names):
        sub = tab[tab.method.isin(names)]
        return sub.loc[sub.score.idxmin(), "method"]

    choice = {
        "smooth_expert": best(SMOOTH),
        "expert": best(PATS),
        "analogue": best(ANALOGUES),
        "gaussian": best(GAUSS),
        "scalar": best(SCALAR),
        "joint_control": best(PATS + ANALOGUES + tuple(GAUSS)),
        "any_control": best(PATS + ANALOGUES + tuple(GAUSS) + SCALAR),
    }
    for key, name in choice.items():
        tab["selected_" + key] = tab.method == name
    tag = task + "_" + prior
    tab.to_csv(HERE / (tag + "_validation.csv"), index=False)
    print(tag, choice, flush=True)
    scores.update(extra(train, test, [choice["analogue"], choice["gaussian"]], 1709))
    scores.update(direct((a, t, x, Q), (b, z, x1), m))
    # Rename the single Gaussian proposal before using the fitted Gaussian label.
    scores["gaussian_single"] = scores["gaussian"]
    selected = {key: scores[name] for key, name in choice.items()}
    scores.update(selected)
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    norm = Q / scale[None, :, None, None]
    for key, obj in (("composite", norm.mean(1)), ("ramp", norm[:, 2])):
        weights = fitted(x, x1, obj, m, SMOOTH)
        scores["adaptive_" + key] = np.einsum("ij,ijk,ik->i", weights, R[:, 2], weights)
        w = solve(np.einsum("i,ijk->jk", m, obj))
        scores["static_" + key] = np.einsum("j,ijk,k->i", w, R[:, 2], w)
    # Verify the original scores are replicated after the independent refits.
    check = (
        pd.read_csv(HERE / (tag + "_ablation.csv"))
        .query('family=="smooth_only" and ref=="history" and metric=="ramp"')
        .set_index("method")
    )
    for key in ("adaptive", "static"):
        got = pd.Series(100 * scores[key + "_composite"]).groupby(test[0].j).mean().mean()
        np.testing.assert_allclose(got, check.loc[key, "mean"], atol=1.0e-7, rtol=0.0)
    refs = {
        "adaptive_composite": "direct",
        "static_composite": "fixed",
        "static_ramp": "nested",
        "adaptive_ramp": "alternative",
        "rank_net": "rank_choice",
        "joint_control": "separate",
        "any_control": "hindsight",
    }
    back = {v: k for k, v in refs.items()}
    data = {refs.get(k, k): dict(ramp=100 * val) for k, val in scores.items()}
    out = comparisons(task, test[0], data, 14).replace({"method": back, "ref": back})
    out["prior"] = prior
    out["ratio"] = out["mean"] / out["ref_mean"]
    out["skill"] = 100 * (1 - out.ratio)
    out.to_csv(HERE / (tag + "_ramp.csv"), index=False)
    print(
        tag,
        out.query(
            "ref=='history' and method in ('adaptive_composite','static_composite','adaptive_ramp','static_ramp','rank_net','joint_control','any_control','gaussian','analogue','smooth_expert')"
        )[["method", "skill", "mean"]]
        .round(3)
        .to_string(index=False),
        flush=True,
    )


def summarize(prior):
    for suffix in ("ramp", "validation"):
        df = pd.concat(
            [pd.read_csv(HERE / (task + "_" + prior + "_" + suffix + ".csv")) for task in WEEKLY],
            ignore_index=True,
        )
        df.to_csv(HERE / (prior + "_" + suffix + ".csv"), index=False)


if __name__ == "__main__":
    prior = sys.argv[1]
    if prior == "chronos":
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        p = pipeline()
        for task in sys.argv[2:] or (
            "proenfo_gfc14",
            "proenfo_gfc17",
            "entsoe_1H",
            "ercot_1H",
            "proenfo_gfc12",
        ):
            print("Chronos-2", task, flush=True)
            run(task, prior, *foundation(task, p))
        if len(sys.argv) == 2:
            summarize(prior)
    elif len(sys.argv) > 2:
        assert prior == "local"
        configure()
        run(sys.argv[2], prior, *panels(sys.argv[2]))
    else:

        def worker(task):
            subprocess.run([sys.executable, "-Bu", __file__, "local", task], check=True)

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(worker, WEEKLY))
        summarize(prior)

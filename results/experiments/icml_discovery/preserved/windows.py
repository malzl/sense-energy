"""What changes in the original decision when the same model is fitted without the constraint?"""

from repair import *
from pathlib import Path

sys.path.insert(0, str(ROOT.parent / "extended"))
from additional import panels as extended_panel, cc
from peak_spans import gap


def action(x):
    assert x.shape[-1] in (168, 48)
    factor = 1 if x.shape[-1] == 168 else 2
    return np.concatenate([np.minimum(gap(x, factor * t), 0.4 / t) for t in (2, 4)], axis=-1)


def select(a):
    tied = np.isclose(a, a.max(1, keepdims=True), atol=1.0e-12, rtol=0.0)
    return tied.argmax(1)


def take(v, j):
    return v[np.arange(len(v)), j]


def run(task, src, pipe):
    if task in ("europe", "neso"):
        tr, te = extended_panel(task, pipe, with_levels=True)
        meta, h, _, y = te
        np.savez(CACHE / f"extended_{task}.npz", h=h, y=y)
        meta.to_csv(CACHE / f"extended_{task}.csv", index=False)
        wt = pd.read_csv(ROOT.parent / "extended" / f"{task}_cost.csv").query(
            'period=="full" and method=="free_joint_fit"'
        )
        v = wt[list(KEY)].to_numpy().ravel()
        wt = pd.read_csv(ROOT.parent / "extended" / f"{task}_cost.csv").query(
            'period=="full" and method=="protected20_joint_fit"'
        )
        w = wt[list(KEY)].to_numpy().ravel()
    else:
        _, (meta, h, y) = cached(task, src)
        weights = pd.read_csv(ROOT / f"{task}_{src}_controls_weights.csv").query(
            'method=="joint_fit"'
        )
        v = weights.loc[weights.power < 0, list(KEY)].to_numpy().ravel()
        w = weights.loc[weights.power == 0.2, list(KEY)].to_numpy().ravel()
    assert abs(w.sum() - 1) < 1.0e-7 and abs(v.sum() - 1) < 1.0e-7
    parts = []
    for lo in range(0, len(y), 96):
        sl = slice(lo, lo + 96)
        z = h[sl]
        obs = y[sl]
        pay = action(z)
        base = pay.mean(1)
        actual = action(obs)
        initial = select(base)
        log = {}
        for name, c, wt in [
            ("history", 0.2, np.eye(len(w))[0]),
            ("direct", 0.2, w),
            ("nested", -np.inf, v),
        ]:
            s = np.stack(list(laws(z, c, lo + 1709)), 1)
            val = action(s)
            if name == "direct":
                np.testing.assert_array_equal(val, np.broadcast_to(pay[:, None], val.shape))
            mu = np.einsum("j,ijk->ik", wt, val.mean(2))
            if name != "nested":
                np.testing.assert_allclose(mu, base, rtol=0.0, atol=1.0e-12)
                mu = base
            j = select(mu)
            event = val[np.arange(len(z)), :, :, initial]
            # Three distributions are compared. Keep the original schedule fixed for the residual peak.
            st = targets(s)
            f = np.stack([st[..., 0], st[..., 2], st[..., 0] - event, event], axis=1)
            f.sort(-1)
            orig = targets(obs)
            yy = np.column_stack(
                [orig[:, 0], orig[:, 2], orig[:, 0] - take(actual, initial), take(actual, initial)]
            )
            Q = grams(np.ascontiguousarray(f), yy)
            costs = 100 * np.einsum("j,ihjk,k->ih", wt, Q, wt)
            log[name] = {
                key: costs[:, q]
                for q, key in enumerate(("peak", "ramp", "remaining", "reduction_crps"))
            }
            log[name].update(
                dict(
                    changed=100.0 * (j != initial),
                    strict=100.0 * (take(base, j) < take(base, initial) - 1.0e-10),
                    miss_old=100.0 * (take(mu, initial) < take(mu, j) - 1.0e-10),
                    change_max=100 * np.max(np.abs(mu - base), 1),
                    realised=100 * take(actual, j),
                    forecast=100 * take(mu, j),
                    forecast_old=100 * take(mu, initial),
                    delta_old=100 * np.abs(take(mu, initial) - take(base, initial)),
                )
            )
        for k in ("peak", "remaining", "reduction_crps", "realised", "changed", "change_max"):
            np.testing.assert_allclose(log["direct"][k], log["history"][k], rtol=0.0, atol=1.0e-10)
            log["direct"][k] = log["history"][k]
        parts.append(log)
    results = {
        name: {k: np.concatenate([x[name][k] for x in parts]) for k in z}
        for name, z in parts[0].items()
    }
    rename = {"direct": "protected", "nested": "free"}
    tab = comparisons(task, meta, results, 14).replace({"method": rename, "ref": rename})
    tab["source"] = src
    tab.to_csv(ROOT / f"{task}_{src}_windows.csv", index=False)
    print(
        task,
        src,
        tab.query(
            'ref=="history" and metric in ("changed","strict","realised","peak","remaining","ramp")'
        )
        .pivot(index="method", columns="metric", values="mean")
        .round(3)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    configure()
    src = sys.argv[1]
    pipe = cc.pipeline() if src == "extended" else None
    for task in sys.argv[2:]:
        run(task, src, pipe)

"""Weekly and daily clinical forecasts with matched controls and cross-trust transfer."""

from pathlib import Path
import sys
import pandas as pd
import numpy as np

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT.parent / "preserved"))
from repair import cached, configure, mass, build, network, solve, CACHE, comparisons
from moments import panels
import weekly_controls as wc


def controls(task, src):
    if src == "archive":
        tr, te = panels(task, src)
    else:
        tr, te = [
            (m, h, np.load(CACHE / f"{src}_{task}_{part}_other.npy"), y)
            for part, (m, h, y) in zip(("train", "test"), cached(task, src), strict=True)
        ]
    m0 = tr[0]
    meta = te[0]
    dates = np.unique(m0.day)
    first = dates[4 * len(dates) // 5]
    # The daily forecasts for day t are issued at 16:30 on t-1, before that day closes.
    lag = 2 if src == "archive" else 7
    fit = np.flatnonzero(m0.day.to_numpy() + lag <= first)
    valid = np.flatnonzero(m0.day.to_numpy() >= first)
    assert m0.day.iloc[fit].max() + lag <= first
    offset = 365 if src == "archive" else 0
    assert m0.day.max() + lag <= offset + meta.day.min()
    a, t, x, Q, vs = wc.design(tr, True)
    b, z, x1, R, scores = wc.design(te, False)
    val = {name: v[valid] for name, v in vs.items()}
    val.update(
        wc.extra(wc.subset(tr, fit), wc.subset(tr, valid), tuple(wc.GAUSS) + wc.ANALOGUES, 2027)
    )
    val.update(
        wc.direct(
            (a[fit], t[fit], x[fit], Q[fit]), (a[valid], t[valid], x[valid]), mass(m0.iloc[fit])
        )
    )
    choices = {k: mass(m0.iloc[valid]) @ v for k, v in val.items()}
    groups = {
        "joint_control": wc.PATS + wc.ANALOGUES + tuple(wc.GAUSS),
        "scalar": wc.SCALAR,
        "analogue": wc.ANALOGUES,
        "fitted_gaussian": tuple(wc.GAUSS),
    }
    best = {k: min(group, key=lambda v: choices[v]) for k, group in groups.items()}
    pd.DataFrame(
        [
            dict(
                task=task,
                method=k,
                score=100 * v,
                fit=len(fit),
                validation=len(valid),
                **{label: (k == j) for label, j in best.items()},
            )
            for k, v in choices.items()
        ]
    ).to_csv(ROOT / (task + "_validation.csv"), index=False)
    print(task, best, flush=True)
    scores.update(wc.extra(tr, te, [best["analogue"], best["fitted_gaussian"]], 1709))
    scores.update(wc.direct((a, t, x, Q), (b, z, x1), mass(m0)))
    scores.update({k: scores[v] for k, v in best.items()})
    m = mass(m0)
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    obj = Q / scale[None, :, None, None]
    for k, g in [("composite", obj.mean(1)), ("ramp", obj[:, 2])]:
        w = solve(np.einsum("i,ijk->jk", m, g))
        scores["static_" + k] = np.einsum("j,ijk,k->i", w, R[:, 2], w)
    np.savez(CACHE / f"{task}_baselines.npz", **scores)


def validation(task, src, budget=False):
    tr, te = cached(task, src)
    if budget:
        from budgeted import get_matrix

        Q, x, _ = get_matrix(tr, True)
        R, h, _ = get_matrix(te, False)
    else:
        Q, x, _ = build(tr, 0.20, True)
        R, h, _ = build(te, 0.20, False)
    m0 = tr[0]
    meta = te[0]
    assert pd.concat([m0, meta]).groupby("j").cluster.nunique().max() == 1
    s0 = m0.cluster.to_numpy()
    s1 = meta.cluster.to_numpy()
    single = np.zeros(len(h))
    conditional = np.zeros(len(h))
    assigned = np.zeros(len(h), bool)

    def fitted(i, j):
        m = mass(m0.iloc[i])
        scale = np.einsum("i,ih->h", m, Q[i, :, 0, 0])
        b = (Q[i] / scale[None, :, None, None])[:, 1:].mean(1)
        w = solve(np.einsum("i,ijk->jk", m, b))
        v = np.mean([network(x[i], h[j], b, m, seed) for seed in (413, 103, 1709)], axis=0)
        return np.einsum("j,ijk,k->i", w, R[j, 2], w), np.einsum("ij,ijk,ik->i", v, R[j, 2], v)

    static, conditional_all = fitted(np.arange(len(x)), np.arange(len(h)))
    for group in np.unique(s1):
        i = np.flatnonzero(s0 != group)
        j = np.flatnonzero(s1 == group)
        assert not np.isin(s0[i], s1[j]).any()
        single[j], conditional[j] = fitted(i, j)
        assigned[j] = True
    assert assigned.all()
    scores = dict(np.load(CACHE / f"{task}_baselines.npz"))
    scores.update(
        {
            "joint_fit": static,
            "joint_network": conditional_all,
            "leave_trust_out": single,
            "network_leave_trust_out": conditional,
        }
    )
    path = (
        ROOT / f"{task}_scores.csv"
        if src == "chronos"
        else ROOT.parent / "preserved" / f"{task}_archive_scores.csv"
    )
    if budget:
        path = path.parent / f"{task}_{src}_budget.csv"
    orig = (
        pd.read_csv(path)
        .assign(**({"power": 0.2} if budget else {}))
        .query('power==.2 and metric=="ramp" and ref=="history"')
        .set_index("method")
    )
    for key in ("joint_fit", "joint_network", "history"):
        np.testing.assert_allclose(
            100 * mass(meta) @ scores[key], orig.loc[key, "mean"], atol=1.0e-7, rtol=0.0
        )
    names = {
        "joint_control": "direct",
        "scalar": "nested",
        "joint_fit": "fixed",
        "joint_network": "separate",
        "static_composite": "alternative",
        "static_ramp": "rank_choice",
    }
    back = {v: k for k, v in names.items()}
    n = meta.groupby("j").j.transform("size")
    threshold = 120 if src == "archive" else 24
    results = []
    for name, keep in [("full", n > 0), ("coverage", n >= threshold)]:
        data = {names.get(k, k): dict(ramp=100 * v[keep.to_numpy()]) for k, v in scores.items()}
        df = comparisons(task, meta[keep], data, 14).replace({"method": back, "ref": back})
        df["sample"] = name
        df["min_origins"] = 1 if name == "full" else threshold
        df["skill"] = 100 * (1 - df["mean"] / df.ref_mean)
        results.append(df)
    output = pd.concat(results, ignore_index=True)
    output.to_csv(
        ROOT / (task + ("_budget_controls.csv" if budget else "_controls.csv")), index=False
    )
    print(
        task,
        output.query(
            'sample=="full" and ref=="history" and method in ("joint_fit","joint_network","leave_trust_out","network_leave_trust_out","joint_control","scalar","static_ramp")'
        )[["method", "skill", "diff", "low", "high"]]
        .round(3)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    configure()
    for task in [arg for arg in sys.argv[1:] if arg != "--budget"]:
        src = "archive" if task == "nhs" else "chronos"
        if not (CACHE / f"{task}_baselines.npz").exists():
            controls(task, src)
        validation(task, src, "--budget" in sys.argv)

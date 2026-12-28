"""Two-hour energy budget using the shared protected schedule implementation."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor

from weekly import CACHE, HERE, PANELS, SEEDS, method, np, pd, read

# isort: split
import budgeted

LABELS = {"direct": "joint_fit", "nested": "joint_network"}


def matrix(job):
    cohort, part = job
    method.configure()
    data = read(cohort, part)
    assert data[1].shape[-1] == 168 and budgeted.C == 0.2
    print(cohort, part, len(data[0]), "cases", flush=True)
    q, x, detail = budgeted.get_matrix(data, part == "fit")
    print(cohort, part, "complete", flush=True)
    return data[0], q, x, detail


def run():
    jobs = [("original", "fit"), *((name, "test") for name in PANELS)]
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("spawn")
    ) as workers:
        (m0, Q, x, _), *tests = workers.map(matrix, jobs)
    assert m0.j.nunique() == 64 and len(m0) == 3136
    m = method.mass(m0)
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    T = (Q / scale[None, :, None, None])[:, 1:].mean(1)
    w = method.solve(np.einsum("i,ijk->jk", m, T))
    h = np.concatenate([test[2] for test in tests])
    v = np.mean([method.network(x, h, T, m, s) for s in SEEDS], axis=0)
    start = 0
    extras = []
    for cohort, (meta, R, _, (locked, changed)) in zip(PANELS, tests, strict=True):
        task = "portugal_weekly_" + cohort
        n = len(meta)
        assert m0.day.max() + 7 <= meta.day.min()
        weights = {
            "history": np.tile(np.eye(len(w))[0], (n, 1)),
            "direct": np.tile(w, (n, 1)),
            "nested": v[start : start + n],
        }
        start += n
        m1 = method.mass(meta)
        scores = {}
        logs = []
        for name, p in weights.items():
            np.testing.assert_allclose(p.sum(1), 1.0, atol=1.0e-10, rtol=0.0)
            assert np.min(p) >= -1.0e-12
            val = np.einsum("ij,ihjk,ik->ih", p, R, p)
            np.testing.assert_allclose(val[:, 0], R[:, 0, 0, 0], atol=1.0e-10, rtol=0.0)
            val[:, 0] = R[:, 0, 0, 0]
            scores[name] = {key: 100 * val[:, j] for j, key in enumerate(method.KEYS)}
            scores[name]["scaled_mean"] = (val / scale).mean(1)
            logs.append(
                dict(
                    task=task,
                    source="chronos",
                    method=LABELS.get(name, name),
                    protected=m1 @ locked,
                    changed=m1 @ np.sum(changed * p, axis=1),
                    **dict(zip(method.KEY, m1 @ p, strict=True)),
                )
            )
        tab = method.comparisons(task, meta, scores, 14).replace({"method": LABELS, "ref": LABELS})
        tab["source"] = "chronos"
        tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"])
        assert (tab[tab.metric == "peak"]["diff"] == 0.0).all()
        with np.load(CACHE / f"{cohort}_20_case_scores.npz") as reference:
            for k, vals in scores["history"].items():
                np.testing.assert_allclose(vals, reference[f"history_{k}"], atol=1e-10, rtol=0.0)
            for now, old in [("direct", "fixed"), ("nested", "separate")]:
                pair = {
                    "history": {k: reference[f"{old}_{k}"] for k in scores[now]},
                    "budget": scores[now],
                }
                diff = method.comparisons(task, meta, pair, 14).query('method=="budget"').copy()
                diff["method"] = LABELS[now]
                diff["ref"] = "power_only"
                diff["skill"] = 100 * (1 - diff["mean"] / diff.ref_mean)
                extras.append(diff)
        tab.to_csv(HERE / f"{task}_chronos_budget.csv", index=False, mode="x")
        pd.DataFrame(logs).to_csv(
            HERE / f"{task}_chronos_budget_weights.csv", index=False, mode="x"
        )
        print(
            cohort,
            tab.query('ref=="history" and method!="history" and metric in ("ramp","peak")')[
                ["method", "metric", "mean", "ref_mean", "skill", "diff", "low", "high", "negative"]
            ]
            .round(5)
            .to_string(index=False),
            flush=True,
        )
    assert start == len(v)
    pd.concat(extras, ignore_index=True).to_csv(
        HERE / "budget_comparison.csv", mode="x", index=False
    )


if __name__ == "__main__":
    method.configure()
    run()

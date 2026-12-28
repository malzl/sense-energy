"""Public weekly Chronos-2 benchmark. Write only task-level results."""

# ruff: noqa: E402
import sys
import time
from pathlib import Path

# isort: split
from socc import apply, direct, shuffle, solve, unit_test

# isort: split

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRESERVED = HERE.parent / "preserved"
sys.path.insert(0, str(PRESERVED))
import repair
from repair import CACHE, KEY, cached, comparisons, configure, crps, gap, mass, targets

TASKS = ("proenfo_gfc14", "proenfo_gfc17", "entsoe_1H", "ercot_1H", "proenfo_gfc12")


def load(task):
    assert task in TASKS
    for part in ("train", "test"):
        for suffix in ("x.npz", "meta.csv"):
            assert (CACHE / f"chronos_{task}_{part}_{suffix}").exists()
    tr, te = cached(task, "chronos")
    for meta, h, y in (tr, te):
        assert np.isfinite(h).all() and np.isfinite(y).all()
        assert y.shape == (len(meta), 168) and h.shape == (len(meta), 28, 168)
        assert np.ptp(meta.j.value_counts().to_numpy()) == 0
        assert np.min(h) >= 0 and np.min(y) >= 0
    assert tr[0].day.max() + 7 <= te[0].day.min()
    return tr, te


def search_all(tr, te, adjacent=False):
    meta, h, y = tr
    test, z, actual = te
    h, z = np.sort(h, axis=1), np.sort(z, axis=1)
    rng = np.random.default_rng(413)
    out = {m: np.full_like(z, np.nan) for m in ["shuffle", "static", "rolling", "pooled"]}
    diagnostics = []
    for j in np.unique(test.j):
        train = np.flatnonzero(meta.j.to_numpy() == j)
        score = np.flatnonzero(test.j.to_numpy() == j)
        assert np.all(np.diff(meta.day.to_numpy()[train]) >= 7)
        assert np.all(np.diff(test.day.to_numpy()[score]) == 7)
        # One template per series. Mimic the historical rank initialisation
        # using the last K normalised observed weeks. Stable ranks break ties.
        init = shuffle(y[train[-28:]])
        out["shuffle"][score] = apply(z[score], init)
        fit, steps, es, vs = solve(h[train], y[train], init, rng, 50000, True, adjacent)
        diagnostics.append(
            dict(
                method="static",
                accepted=steps,
                energy_ratio=es,
                variogram_ratio=vs,
                cases=len(train),
            )
        )
        out["static"][score] = apply(z[score], fit)
        for pos, i in enumerate(score):
            # Previous observed weeks first become available after seven days.
            previous = score[:pos]
            assert np.all(test.day.to_numpy()[previous] + 7 <= test.day.to_numpy()[i])
            a = np.concatenate([h[train], z[previous]])[-60:]
            b = np.concatenate([y[train], actual[previous]])[-60:]
            fit, steps, es, vs = solve(a, b, fit, rng, 100, pos == 0, adjacent)
            diagnostics.append(
                dict(
                    method="rolling",
                    accepted=steps,
                    energy_ratio=es,
                    variogram_ratio=vs,
                    cases=len(b),
                )
            )
            out["rolling"][i] = apply(z[i : i + 1], fit)[0]
    # One shared template for the task. This extra control gives all methods
    # access to the same pooled training rows and no test labels.
    if meta.j.min() == meta.j.max():
        out["pooled"] = out["static"].copy()
        diagnostics.append({**diagnostics[0], "method": "pooled"})
    else:
        idx = np.lexsort((meta.j.to_numpy(), meta.day.to_numpy()))
        init = shuffle(y[idx[-28:]])
        fit, steps, es, vs = solve(h, y, init, np.random.default_rng(413), 50000, True, adjacent)
        diagnostics.append(
            dict(method="pooled", accepted=steps, energy_ratio=es, variogram_ratio=vs, cases=len(y))
        )
        out["pooled"] = apply(z, fit)
    for arr in out.values():
        np.testing.assert_array_equal(np.sort(arr, axis=1), z)
    return out, pd.DataFrame(diagnostics).groupby("method").mean().reset_index()


def action(x):
    return np.concatenate([np.minimum(gap(x, t), 0.4 / t) for t in (2, 4)], axis=-1)


def select(a):
    tied = np.isclose(a, a.max(1, keepdims=True), atol=1.0e-12, rtol=0.0)
    return tied.argmax(1)


def score(a, y, initial, scale):
    funcs = targets(a)
    truth = targets(y)
    vals = crps(np.swapaxes(funcs, 1, 2), truth)
    out = {k: 100 * vals[:, i] for i, k in enumerate(["peak", "total", "ramp"])}
    out["scaled_mean"] = (vals / scale).mean(1)
    energy, var = direct(a, y)
    out["energy"] = 100 * energy
    out["variogram"] = 100 * var
    pay = action(a)
    actual = action(y)
    mu = pay.mean(1)
    r = np.arange(len(y))
    j = select(mu)
    old = pay[r, :, initial]
    out["remaining"] = 100 * crps(funcs[:, :, 0] - old, truth[:, 0] - actual[r, initial])
    out["reduction_crps"] = 100 * crps(old, actual[r, initial])
    out["changed"] = 100.0 * (j != initial)
    out["realised"] = 100 * actual[r, j]
    return out


def evaluate(task, tr, te, alternatives):
    meta, h, y = te
    initial = select(action(h).mean(1))
    mean = crps(targets(tr[1]).transpose(0, 2, 1), targets(tr[2]))
    scale = mass(tr[0]) @ mean
    results = {
        name: score(a, y, initial, scale) for name, a in dict(history=h, **alternatives).items()
    }
    # Independently recreate all component scores and verify the benchmark.
    wt = pd.read_csv(PRESERVED / f"{task}_chronos_weights.csv").query(
        'power==0.20 and method=="joint_fit"'
    )
    assert len(wt) == 1
    w = wt[list(KEY)].to_numpy().ravel()
    assert np.min(w) > -1e-10 and abs(w.sum() - 1) < 1e-10
    R, _, _ = repair.build(te, 0.20, False)
    mix = np.einsum("j,ihjk,k->ih", w, R, w)
    joint = {
        key: 100 * mix[:, i] for i, key in enumerate(repair.KEYS + repair.NAMES + ("variogram",))
    }
    keys = ("peak", "total", "ramp", "energy", "variogram")
    same = ("peak", "remaining", "reduction_crps", "realised", "changed")
    for i, k in enumerate(repair.KEYS + repair.NAMES + ("variogram",)):
        if k in keys:
            np.testing.assert_allclose(
                results["history"][k], 100 * R[:, i, 0, 0], atol=1.0e-8, rtol=0.0
            )
    results["fixed"] = {k: joint[k] for k in keys}
    results["fixed"]["scaled_mean"] = (mix[:, :3] / scale).mean(1)
    np.testing.assert_allclose(results["history"]["peak"], joint["peak"], atol=1e-9, rtol=0.0)
    # For every mixture component, check every candidate action on every member.
    for lo in range(0, len(y), 96):
        z = h[lo : lo + 96]
        orig = action(z)
        for v in repair.laws(z, 0.2, lo + 1709):
            np.testing.assert_array_equal(orig, action(v))
    for k in same:
        results["fixed"][k] = results["history"][k]
    ref = pd.read_csv(PRESERVED / f"{task}_chronos_scores.csv").query(
        'power==0.2 and ref=="history"'
    )
    wref = pd.read_csv(PRESERVED / f"{task}_chronos_windows.csv").query('ref=="history"')
    for method in ("history", "fixed"):
        m = "joint_fit" if method == "fixed" else method
        for k, r in results[method].items():
            if k in keys or k == "scaled_mean":
                wanted = ref.loc[(ref.method == m) & (ref.metric == k), "mean"].item()
            else:
                mm = "protected" if m == "joint_fit" else m
                wanted = wref.loc[(wref.method == mm) & (wref.metric == k), "mean"].item()
            np.testing.assert_allclose(mass(meta) @ r, wanted, atol=1.0e-7, rtol=0.0)
    table = comparisons(task, meta, results, 14).replace(
        {"method": {"fixed": "joint_fit"}, "ref": {"fixed": "joint_fit"}}
    )
    table = table[table.method != table.ref].copy()
    table["skill"] = 100 * (1 - table["mean"] / table["ref_mean"].where(table["ref_mean"] > 0))
    table.loc[table.metric.isin(["changed", "realised"]), "skill"] = np.nan
    return table


def run(task, adjacent=False):
    tic = time.monotonic()
    tr, te = load(task)
    alternatives, diagnostics = search_all(tr, te, adjacent)
    print(task, "fit seconds", round(time.monotonic() - tic, 2), flush=True)
    table = evaluate(task, tr, te, alternatives)
    diagnostics["task"] = task
    if adjacent:
        task = task + "_adjacent"
    diagnostics.to_csv(HERE / (task + "_diagnostics.csv"), index=False)
    table.to_csv(HERE / (task + "_comparisons.csv"), index=False)
    print(task, "elapsed", round(time.monotonic() - tic, 2), "seconds", flush=True)
    print(
        table.query(
            'ref=="history" and metric in ("peak","total","ramp","energy","variogram","remaining")'
        )
        .pivot(index="method", columns="metric", values="skill")
        .round(3)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    configure()
    adjacent = "--adjacent" in sys.argv
    unit_test(adjacent)
    for task in [arg for arg in sys.argv[1:] if arg != "--adjacent"] or TASKS:
        run(task, adjacent)

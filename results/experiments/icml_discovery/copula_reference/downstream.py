"""Fit the protected CRPS mixture to the full SOCC ensemble.

The two stages use the same fitting period, with no test labels available.
All comparison intervals condition on the fitted template and mixture.
"""

from compare import (
    HERE,
    KEY,
    TASKS,
    action,
    comparisons,
    configure,
    crps,
    load,
    mass,
    repair,
    select,
    targets,
)
from socc import apply, shuffle, solve

# isort: split

import sys
import time

import numpy as np
import pandas as pd


def static(tr, te):
    meta, h, y = tr
    test, z, _ = te
    rng = np.random.default_rng(413)
    rolled, post = np.empty_like(h), np.empty_like(z)
    for j in np.unique(test.j):
        train = np.flatnonzero(meta.j.to_numpy() == j)
        score = np.flatnonzero(test.j.to_numpy() == j)
        template = shuffle(y[train[-28:]])
        a = np.sort(h[train], axis=1)
        fit, *_ = solve(a, y[train], template, rng, 50000, True)
        rolled[train] = apply(a, fit)
        post[score] = apply(np.sort(z[score], axis=1), fit)
        # Reproduce the main RNG stream, omitting optional rolling updates.
        for _ in score:
            for high in (168, 28, 27):
                rng.integers(0, high, 100)
    for original, repaired in ((h, rolled), (z, post)):
        np.testing.assert_array_equal(np.sort(original, axis=1), np.sort(repaired, axis=1))
    return rolled, post


def mixture_train(meta, h, y, c):
    terms = []
    for lo in range(0, len(y), 96):
        z = h[lo : lo + 96]
        p = np.stack(list(repair.laws(z, c, lo + 413)), axis=1)
        for a in range(p.shape[1]):
            if c >= 0:
                repair.checked(p[:, a], z, c, False)
            else:
                np.testing.assert_array_equal(np.sort(p[:, a], axis=1), np.sort(z, axis=1))
        v = np.ascontiguousarray(targets(p).transpose(0, 3, 1, 2))
        v.sort(-1)
        q = repair.grams(v, targets(y[lo : lo + 96]))
        terms.append(q)
    q = np.einsum("i,ihjk->hjk", mass(meta), np.concatenate(terms))
    scaled = q / q[:, 0, 0, None, None]
    return repair.solve(scaled[1:].mean(0))


def mixture_test(z, obs, c, w, orig, seed):
    # Evaluate the mixture analytically. The baseline decision is always
    # selected by the original static SOCC ensemble.
    f_hist = action(orig)
    mean_hist = f_hist.mean(1)
    old = select(mean_hist)
    oracle = action(obs)
    ix = np.arange(len(obs))
    if w is None:
        p = z[:, None]
        w = np.ones(1)
    else:
        p = np.stack(list(repair.laws(z, c, seed)), axis=1)
    for j in range(p.shape[1]):
        np.testing.assert_array_equal(np.sort(p[:, j], axis=1), np.sort(z, axis=1))
        if c >= 0:
            repair.checked(p[:, j], z, c, False)
    pay = action(p)
    mean = np.einsum("k,ikj->ij", w, pay.mean(2))
    if c >= 0.20:
        np.testing.assert_array_equal(pay, np.broadcast_to(f_hist[:, None], pay.shape))
        np.testing.assert_allclose(mean, mean_hist, atol=1.0e-12, rtol=0.0)
        mean = mean_hist
    chosen = select(mean)
    event = pay[ix, :, :, old]
    target = oracle[ix, old]
    f = targets(p)
    v = targets(obs)
    values = np.concatenate(
        (f.transpose(0, 3, 1, 2), (f[..., 0] - event)[:, None], event[:, None]), axis=1
    )
    y = np.column_stack([v, v[:, 0] - target, target])
    values = np.ascontiguousarray(values)
    values.sort(-1)
    Q = repair.grams(values, y)
    np.testing.assert_allclose(
        Q.diagonal(axis1=-2, axis2=-1), crps(values, y[:, :, None]), atol=1.0e-9, rtol=0.0
    )
    scores = 100 * np.einsum("j,ihjk,k->ih", w, Q, w)
    result = {
        label: scores[:, idx]
        for idx, label in enumerate(("peak", "total", "ramp", "remaining", "reduction_crps"))
    }
    for key, metric in (("energy", repair.energy), ("variogram", repair.variogram)):
        result[key] = 100 * np.einsum("j,ijk,k->i", w, metric(p, obs), w)
    result.update(
        changed=100.0 * (chosen != old),
        realised=100 * oracle[ix, chosen],
        max_change=100 * np.max(np.abs(mean - mean_hist), axis=1),
    )
    return result


def estimate(task):
    start = time.monotonic()
    tr, te = load(task)
    h, z = static(tr, te)
    meta, base, y = te
    print(task, "SOCC in", round(time.monotonic() - start, 1), "s", flush=True)
    records = {}
    weights = []
    for name, c in [
        ("history", -1.0e6),
        ("direct", 0.0),
        ("fixed", 0.2),
        ("separate", 0.05),
        ("nested", -1.0e6),
        ("alternative", 0.0),
    ]:
        if name in ("history", "direct"):
            w = None
        else:
            w = mixture_train(tr[0], h, tr[2], c)
            weights.append(dict(method=name, task=task, **dict(zip(KEY, w, strict=True))))
        inputs = base if name == "history" else z
        blocks = []
        for lo in range(0, len(y), 96):
            sl = slice(lo, lo + 96)
            blocks.append(mixture_test(inputs[sl], y[sl], c, w, z[sl], 1709 + lo))
        records[name] = {key: np.concatenate([q[key] for q in blocks]) for key in blocks[0]}
    for key in ("peak", "remaining", "reduction_crps", "changed", "realised", "max_change"):
        np.testing.assert_allclose(
            records["fixed"][key], records["direct"][key], atol=1.0e-9, rtol=0.0
        )
        records["fixed"][key] = records["direct"][key]
    np.testing.assert_allclose(
        records["separate"]["peak"], records["direct"]["peak"], atol=1.0e-9, rtol=0.0
    )
    records["separate"]["peak"] = records["direct"]["peak"]
    np.testing.assert_allclose(
        records["alternative"]["peak"], records["direct"]["peak"], atol=1.0e-9, rtol=0.0
    )
    records["alternative"]["peak"] = records["direct"]["peak"]
    old = (
        pd.read_csv(HERE / (task + "_comparisons.csv"))
        .query('method=="static" and ref=="history"')
        .set_index("metric")
    )
    for key in ("peak", "total", "ramp", "energy", "variogram", "realised"):
        np.testing.assert_allclose(
            mass(meta) @ records["direct"][key], old.loc[key, "mean"], atol=1.0e-7, rtol=0.0
        )
        np.testing.assert_allclose(
            mass(meta) @ records["history"][key], old.loc[key, "ref_mean"], atol=1.0e-7, rtol=0.0
        )
    np.testing.assert_allclose(
        mass(meta) @ records["history"]["changed"], old.loc["changed", "mean"], atol=1e-8, rtol=0.0
    )
    labels = {
        "alternative": "peak_only",
        "direct": "SOCC",
        "fixed": "protected20",
        "separate": "protected05",
        "nested": "free",
    }
    tab = comparisons(task, meta, records, 14).replace({"method": labels, "ref": labels})
    tab = tab[tab.method != tab.ref].copy()
    tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"].where(tab["ref_mean"] > 0))
    tab.loc[tab.metric.isin(["changed", "realised", "max_change"]), "skill"] = np.nan
    tab.to_csv(HERE / (task + "_stacked.csv"), index=False, float_format="%.11g")
    pd.DataFrame(weights).replace({"method": labels}).to_csv(
        HERE / (task + "_stacked_weights.csv"), index=False, float_format="%.11g"
    )
    print(task, "seconds", round(time.monotonic() - start, 1), flush=True)
    print(
        tab.query('ref=="SOCC"')
        .pivot(index="method", columns="metric", values="mean")
        .round(3)
        .to_string(),
        flush=True,
    )
    print(
        tab.query('ref=="history" and metric in ("ramp","peak","total","variogram","energy")')
        .pivot(index="method", columns="metric", values="skill")
        .round(3)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    configure()
    for task in sys.argv[1:] or TASKS:
        estimate(task)

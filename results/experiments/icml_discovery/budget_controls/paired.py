"""Reproduce the two-hour budget mixture and compare with frozen weekly controls."""

# ruff: noqa: E402
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for lib in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "NUMBA"):
    os.environ[lib + "_NUM_THREADS"] = "1"
for folder in ("extended", "preserved"):
    sys.path.insert(0, str(BASE / folder))

import additional as ad
import budgeted
import numpy as np
import pandas as pd
import prior
import repair as rp
import scalar
import weekly_controls as wc

TASKS = (
    "proenfo_gfc12",
    "proenfo_gfc14",
    "proenfo_gfc17",
    "entsoe_1H",
    "ercot_1H",
    "neso",
    "europe",
)
EXTENDED = {"neso", "europe"}
ALIASES = {
    "budget": "nested",
    "history": "history",
    "joint_control": "direct",
    "scalar": "alternative",
    "static_composite": "fixed",
    "static_ramp": "separate",
}


def fev_levels(task, panels):
    """Match chronos_control.panels, reusing cached Chronos forecasts."""
    y, ts, d, gap, start, first, _ = prior.frame(task)
    assert d == 7 and gap == 0
    first = start - 7 * ((start - first) // 7)
    days = np.arange(first - 28 * 7, len(ts) - d + 1, d)
    assert days.min() >= 28 and days[-1] + 7 == len(ts)
    j, q = prior.pairs(y, days, d)
    context = q[:, None] + np.arange(-28, 0)
    norm = prior.fill(y)[j[:, None], context].reshape(len(q), 672).mean(1)
    truth = y[j[:, None], q[:, None] + np.arange(7)].reshape(len(q), 168)
    assert np.isfinite(truth).all() and (norm > 0).all()
    for train, (meta, h, target) in zip((True, False), panels, strict=True):
        idx = np.flatnonzero((q >= first) & (q + d <= start) if train else (q >= start))
        np.testing.assert_array_equal(meta.j, j[idx])
        np.testing.assert_array_equal(meta.day, q[idx])
        np.testing.assert_allclose(truth[idx] / norm[idx, None], target, atol=1.0e-12, rtol=0.0)
        donors = []
        for r in idx:
            earlier = np.flatnonzero((j == j[r]) & (q + d <= q[r]))[-28:]
            assert 20 <= len(earlier) <= 28
            donors.append(earlier[np.floor(prior.GRID * len(earlier)).astype(int)])
        donors = np.stack(donors)
        assert np.all(q[donors] + 7 <= q[idx, None])
        assert np.all(j[donors] == j[idx, None])
        old = truth[donors] / norm[idx, None, None]
        yield meta, h, old, target


def extended_levels(task, panels):
    """Restore observed history with the same weekly boundaries as additional.panels."""
    source, hashes = {"neso": ad.neso, "europe": ad.europe}[task]()
    pd.testing.assert_frame_equal(
        pd.DataFrame(hashes), pd.read_csv(BASE / "extended" / f"{task}_sources.csv")
    )
    for meta, h, target in panels:
        old = np.full_like(h, np.nan)
        assert (meta.day % 7 == 0).all()
        week = ad.START + meta.day.to_numpy() // 7
        for j, series in enumerate(source.values()):
            ts = series.index
            take = np.flatnonzero((ts.dayofweek == 0) & (ts.hour == 0))
            assert np.all(np.diff(take) == 168)
            take = take[take + 168 <= len(series)]
            paths = series.to_numpy()[take[:, None] + np.arange(168)]
            ix = np.flatnonzero(meta.j.to_numpy() == j)
            w = week[ix]
            assert w.min() >= ad.CONTEXT + ad.ERRORS
            np.testing.assert_array_equal(ts[take[w]], pd.to_datetime(meta.date.iloc[ix]))
            norm = paths[w[:, None] + np.arange(-ad.CONTEXT, 0)].reshape(len(w), 672).mean(1)
            np.testing.assert_allclose(paths[w] / norm[:, None], target[ix], atol=1.0e-12, rtol=0.0)
            old[ix] = paths[w[:, None] + np.arange(-ad.ERRORS, 0)] / norm[:, None, None]
        assert np.isfinite(old).all()
        yield meta, h, old, target


def frozen_choices(task):
    path = (
        BASE / "extended" / f"{task}_validation.csv"
        if task in EXTENDED
        else BASE / "neural_load" / f"{task}_chronos_validation.csv"
    )
    val = pd.read_csv(path)
    choices = {}
    for key, pool in (
        ("joint_control", wc.PATS + wc.ANALOGUES + tuple(wc.GAUSS)),
        ("scalar", wc.SCALAR),
    ):
        choices[key] = val.loc[val["selected_" + key], "method"].item()
        subset = val[val.method.isin(pool)]
        assert set(subset.method) == set(pool)
        assert subset.loc[subset.score.idxmin(), "method"] == choices[key]
    assert choices["joint_control"] in wc.PATS
    return choices


def scalar_knots(choice, train, test, scales, m, reference):
    """Individual rank masses, not cumulative probabilities, in test case order."""
    a, t, x = train
    b, z, x1 = test
    if choice == "rank_cal":
        cum = scalar.isotonic(scalar.terms(a, t), m)
        cum = np.broadcast_to(cum, (len(z), 1, b.shape[-1] - 1))
    else:
        kind = {"rank_net": "ranks", "affine_net": "affine"}[choice]
        params = np.mean(
            [scalar.model(x, x1, a, t, scales, m, seed, kind) for seed in (413, 103, 1709)], axis=0
        )
        if choice == "affine_net":
            center = b.mean(-1)
            spread = np.maximum(b.std(-1), np.maximum(0.05 * center, 0.01))
            shift = spread * 2 * params[:, :, 0]
            slope = np.exp(params[:, :, 1] * 1.5)
            b = np.maximum(
                0.0,
                center[:, :, None]
                + shift[:, :, None]
                + slope[:, :, None] * (b - center[:, :, None]),
            )
            cum = np.broadcast_to(
                np.arange(1, b.shape[-1]) / b.shape[-1], (*b.shape[:2], b.shape[-1] - 1)
            )
        else:
            cum = params
    x = b[:, 0, :]
    prob = np.diff(cum[:, 0, :], prepend=0.0, append=1.0, axis=1)
    assert x.shape == prob.shape == (len(z), 28) and np.all(np.diff(x, axis=1) >= 0)
    assert prob.min() >= -1.0e-14
    prob = np.maximum(prob, 0.0)
    prob = prob / prob.sum(1, keepdims=True)
    # Independent discrete CRPS by pairwise absolute distances.
    expected = np.sum(prob * np.abs(x - z[:, 0, None]), axis=1)
    distances = np.abs(x[:, :, None] - x[:, None, :])
    got = 100 * (expected - 0.5 * np.einsum("ij,ijk,ik->i", prob, distances, prob))
    np.testing.assert_allclose(got, reference, atol=1.0e-10, rtol=0.0)
    return x, prob


def controls(train, test, choices):
    a, t, x, Q, _ = wc.design(train, True)
    b, z, x1, R, scores = wc.design(test, False)
    m = rp.mass(train[0])
    scores.update(wc.direct((a, t, x, Q), (b, z, x1), m))
    out = {key: 100 * scores[name] for key, name in {"history": "history", **choices}.items()}
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    norm = Q / scale[None, :, None, None]
    for key, obj in (("composite", norm.mean(1)), ("ramp", norm[:, 2])):
        w = rp.solve(np.einsum("i,ijk->jk", m, obj))
        out["static_" + key] = 100 * np.einsum("j,ijk,k->i", w, R[:, 2], w)
    knots = scalar_knots(
        choices["scalar"],
        (a[:, 2:3], t[:, 2:3], x),
        (b[:, 2:3], z[:, 2:3], x1),
        scale[2:3],
        m,
        out["scalar"],
    )
    return out, knots


def evaluate(task):
    assert task in TASKS
    for part in ("train", "test"):
        for suffix in ("x.npz", "meta.csv"):
            assert (rp.CACHE / f"chronos_{task}_{part}_{suffix}").exists()
    panels = rp.cached(task, "chronos")
    choices = frozen_choices(task)
    print(task, choices, flush=True)
    levels = extended_levels if task in EXTENDED else fev_levels
    train, test = levels(task, panels)
    meta = test[0]
    assert train[0].day.max() + 7 <= meta.day.min()
    np.testing.assert_array_equal(meta.cluster, meta.j)
    assert test[1].shape == (len(meta), 28, 168)
    vals, knots = controls(train, test, choices)
    mass = rp.mass(meta)
    checks = []

    def audit(file, method, metric, actual, expected):
        np.testing.assert_allclose(
            actual, expected, atol=1.0e-7, rtol=0.0, err_msg=f"{task} {method} {metric}"
        )
        checks.append(
            dict(
                task=task,
                file=str(file.relative_to(BASE)),
                method=method,
                metric=metric,
                actual=actual,
                expected=expected,
                abs_error=abs(actual - expected),
            )
        )

    if task in EXTENDED:
        file = BASE / "extended" / f"{task}_controls.csv"
        ctr = pd.read_csv(file).query('period=="full"')
        paired_file = BASE / "extended" / "paired.csv"
        paired = (
            pd.read_csv(paired_file)
            .query('task==@task and period=="full" and cap_percent==20')
            .set_index("ref")
        )
        for key in vals:
            if key == "static_ramp":
                continue
            assert paired.loc[key, "source"] == choices.get(key, key)
            audit(paired_file, key, "ramp", mass @ vals[key], paired.loc[key, "ref_crps"])
    else:
        file = BASE / "neural_load" / f"{task}_chronos_ramp.csv"
        ctr = pd.read_csv(file)
    ctr = ctr.query('ref=="history" and metric=="ramp"').set_index("method")
    for key in vals:
        audit(file, key, "ramp", mass @ vals[key], ctr.loc[key, "mean"])
    if os.environ.get("SAVE_SCALAR") == "1":
        assert rp.CACHE.resolve().is_relative_to("/tmp")
        f = rp.CACHE / f"{task}_scalar_cdf.npz"
        np.savez(f, x=knots[0], p=knots[1])
        with np.load(f) as check:
            np.testing.assert_array_equal(check["x"], knots[0])
            np.testing.assert_array_equal(check["p"], knots[1])
    print(task, "control means verified", flush=True)
    wt = pd.read_csv(BASE / "preserved" / f"{task}_chronos_budget_weights.csv").query(
        'method=="joint_fit"'
    )
    w = wt[list(rp.KEY)].to_numpy().ravel()
    assert len(w) == len(rp.KEY) and w.min() >= -1.0e-12 and abs(w.sum() - 1.0) < 1.0e-9
    R, _, _ = budgeted.get_matrix(panels[1], False)
    budget = 100 * np.einsum("j,ihjk,k->ih", w, R, w)
    history = 100 * R[:, :, 0, 0]
    np.testing.assert_allclose(budget[:, 0], history[:, 0], atol=1.0e-8, rtol=0.0)
    np.testing.assert_allclose(vals["history"], history[:, 2], atol=1.0e-8, rtol=0.0)
    file = BASE / "schedules" / f"{task}_chronos_scores.csv"
    reference = pd.read_csv(file).query('method=="budget" and ref=="history"').set_index("metric")
    for col, name in enumerate(rp.KEYS):
        audit(file, "budget", name, mass @ budget[:, col], reference.loc[name, "mean"])
        audit(file, "history", name, mass @ history[:, col], reference.loc[name, "ref_mean"])
    vals["budget"] = budget[:, 2]
    # The common bootstrap only accepts a fixed list of reference names.
    back = {v: k for k, v in ALIASES.items()}
    tab = rp.comparisons(
        task, meta, {ALIASES[k]: {"ramp": v} for k, v in vals.items()}, 14
    ).replace({"method": back, "ref": back})
    tab = tab.query('method=="budget" and ref!="budget"').copy()
    assert set(tab.ref) == set(vals) - {"budget"}
    tab["source"] = tab.ref.map(choices).fillna(tab.ref)
    tab["skill"] = 100 * (1 - tab["mean"] / tab["ref_mean"])
    for metric in ("diff", "low", "high"):
        audit(
            file,
            "budget",
            "ramp_vs_history_" + metric,
            tab.loc[tab.ref == "history", metric].item(),
            reference.loc["ramp", metric],
        )
    print(
        task,
        tab[["ref", "mean", "ref_mean", "diff", "low", "high", "skill"]].to_string(index=False),
        flush=True,
    )
    return tab, pd.DataFrame(checks)


if __name__ == "__main__":
    rp.configure()
    tables = []
    audits = []
    for task in sys.argv[1:] or TASKS:
        tab, audit = evaluate(task)
        tables.append(tab)
        audits.append(audit)
    if not sys.argv[1:]:
        pd.concat(tables, ignore_index=True).to_csv(HERE / "paired.csv", index=False)
        pd.concat(audits, ignore_index=True).to_csv(HERE / "audit.csv", index=False)

"""Sensitivity of the joint adjustment and reweighting to the number of paths.

Run from the same directory as joint.py and reweight.py with PathFM forecasts.
The script writes only panel aggregates. For usage see sizes_out/README.md.
"""

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
from reweight import fit, score
from transport import inputs, prepare, mass, weighted, ramp, minimum, crps, summary
from joint import recalibrate, reconstruct
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

TASKS = ("sites", "brazil", "ontario")
SIZES = (14, 28, 56, 112)


def permutations(data, random):
    n = len(data["y"])
    assert data["x"].shape == (n, 112, 168)
    p = np.asarray([random.permutation(112) for _ in range(n)])
    assert np.all(np.sort(p, axis=1) == np.arange(112))
    return p


def subset(data, p, k):
    # Keep the native tie order, including for the exact full-size check.
    chosen = np.sort(p[:, :k], axis=1)
    if k == 112:
        x = data["x"]
    else:
        x = data["x"][np.arange(len(chosen))[:, None], chosen]
    out = dict(data, x=x)
    prepare(out)
    return out


def discrepancy(x, target, p=None):
    """Exact integral of the squared CDF difference, in score units."""
    if p is None:
        p = np.full_like(x, 1 / x.shape[1])
    z = np.concatenate((x, target), axis=1)
    signed = np.concatenate((p, np.full_like(target, -1 / target.shape[1])), axis=1)
    ix = np.argsort(z, axis=1)
    d = np.diff(np.take_along_axis(z, ix, axis=1), axis=1)
    c = np.cumsum(np.take_along_axis(signed, ix, axis=1), axis=1)
    return 100 * (d * c[:, :-1] ** 2).sum(1)


def losses(path, m, r, y, truth, p=None):
    out = {}
    for name, pred, obs in [
        ("limit", m, truth),
        ("ramp", r, ramp(y)),
        ("peak", path.max(2), y.max(1)),
    ]:
        vals = summary(pred, obs, name) if p is None else score(pred, p, obs, name)
        for key in (name, name + "_above90", name + "_loss90"):
            out[key] = vals[key]
    h = path.transpose(0, 2, 1)
    if p is None:
        out["hour"] = crps(h, y).mean(1)
    else:
        b, t, n = h.shape
        z = score(h.reshape(b * t, n), np.repeat(p, t, axis=0), y.ravel(), "hour")
        out["hour"] = z["hour"].reshape(b, t).mean(1)
    return out


def compare(train, test):
    q = recalibrate(train, test, "limit")
    a = recalibrate(train, test, "ramp")
    x, y, m = test["x"], test["y"], test["m"]
    r = ramp(x)
    w, diag = fit(m, r, q, a)
    assert w.min() >= 0 and np.isfinite(diag).all()
    np.testing.assert_allclose(w.sum(1), 1.0, atol=1.0e-10, rtol=0.0)
    assert (diag[:, 1] <= diag[:, 0] + 1.0e-12).all()
    metrics = {"native": {}, "joint": {}, "reweight": {}}
    extra = {}
    for i in range(0, len(x), 64):
        sl = slice(i, i + 64)
        cap = np.where(m[sl] <= 0.0, 0.0, q[sl])
        z, b, rad = reconstruct(x[sl], m[sl], cap, a[sl])
        mz = np.maximum(0.0, minimum(z))
        rz = ramp(z)
        np.testing.assert_allclose(mz, cap, atol=1.0e-8, rtol=0.0)
        np.testing.assert_allclose(rz, b, atol=1.0e-8, rtol=0.0)
        np.testing.assert_allclose(np.abs(z - x[sl]).max(2), rad, atol=1.0e-8, rtol=0.0)
        np.testing.assert_allclose(
            np.maximum(0.0, z - mz[:, :, None]),
            np.maximum(0.0, x[sl] - m[sl, :, None]),
            atol=1.0e-8,
            rtol=0.0,
        )
        for method, path, levels, changes, p in [
            ("native", x[sl], m[sl], r[sl], None),
            ("joint", z, mz, rz, None),
            ("reweight", x[sl], m[sl], r[sl], w[sl]),
        ]:
            scores = losses(path, levels, changes, y[sl], test["ymin"][sl], p)
            scores["cdf_limit"] = discrepancy(levels, q[sl], p)
            scores["cdf_ramp"] = discrepancy(changes, a[sl], p)
            scores["cdf_sum"] = scores["cdf_limit"] + scores["cdf_ramp"]
            for key, vals in scores.items():
                metrics[method].setdefault(key, []).append(vals)
        extra.setdefault("joint_clipped_pct", []).append(
            100 * (np.abs(rz - a[sl]) > 1.0e-8).mean(1)
        )
    results = {
        name: {k: np.concatenate(v) for k, v in s.items()}
        for name, s in metrics.items()
    }
    for j, key in enumerate(("native", "reweight")):
        np.testing.assert_allclose(
            diag[:, j], results[key]["cdf_sum"], atol=1.0e-8, rtol=0.0
        )
    details = {k: np.concatenate(v) for k, v in extra.items()}
    details.update(
        initial=diag[:, 0],
        fit=diag[:, 1],
        joint=results["joint"]["cdf_sum"],
        gap=diag[:, 2],
        iterations=diag[:, 3],
        ess=1 / (w**2).sum(1),
        mass_moved=50 * np.abs(w - 1 / w.shape[1]).sum(1),
    )
    return results, details


def run(args, t):
    seed = np.random.SeedSequence(413).spawn(len(TASKS))[TASKS.index(t)]
    random = np.random.default_rng(seed)
    tr, te = [inputs(args, t, s) for s in ("train", "test")]
    tr_ix = permutations(tr, random)
    te_ix = permutations(te, random)
    wt = mass(te)
    boot = weighted(te)
    rows = []
    fits = []
    diffs = {}
    for k in SIZES:
        print(t, k, len(tr["x"]), len(te["x"]), flush=True)
        res, diag = compare(subset(tr, tr_ix, k), subset(te, te_ix, k))
        base = dict(task=t, members=k, train=len(tr_ix), n=len(te_ix))
        f = dict(base, **{j: wt @ v for j, v in diag.items()})
        f["ess_pct"] = 100 * f["ess"] / k
        f["max_gap"] = diag["gap"].max()
        f["missed_tolerance"] = int(np.sum(diag["gap"] > 1.0e-7))
        f["residual_pct"] = (
            100 * f["fit"] / f["initial"] if f["initial"] > 0 else np.nan
        )
        fits.append(f)
        for key, joint in res["joint"].items():
            native = res["native"][key]
            rw = res["reweight"][key]
            vals = np.column_stack([joint - rw, joint - native, rw - native])
            lo, hi = np.percentile(boot @ vals, [2.5, 97.5], axis=0)
            row = dict(
                base,
                measure=key,
                native=wt @ native,
                reweight=wt @ rw,
                joint=wt @ joint,
            )
            for i, name in enumerate(
                ("joint_minus_reweight", "joint_minus_native", "reweight_minus_native")
            ):
                row[name] = wt @ vals[:, i]
                row[name + "_low"] = lo[i]
                row[name + "_high"] = hi[i]
            rows.append(row)
            diffs[k, key] = vals[:, 0]
        print(
            t,
            k,
            {
                row["measure"]: round(row["joint_minus_reweight"], 6)
                for row in rows
                if row["members"] == k and row["measure"] in ("limit", "ramp", "hour")
            },
            flush=True,
        )
    for row in rows:
        key = row["measure"]
        change = diffs[row["members"], key] - diffs[112, key]
        row["difference_vs_112"] = wt @ change
        row["difference_vs_112_low"], row["difference_vs_112_high"] = np.percentile(
            boot @ change, [2.5, 97.5]
        )
    scores = pd.DataFrame(rows)
    diagnostics = pd.DataFrame(fits)
    if args.check is not None:
        prev = pd.read_csv(args.check / (t + "_paired.csv")).set_index("measure")
        now = scores.query("members==112").set_index("measure").loc[prev.index]
        for old, new in (
            ("native", "native"),
            ("joint", "joint"),
            ("reweight", "reweight"),
            ("low", "joint_minus_reweight_low"),
            ("high", "joint_minus_reweight_high"),
        ):
            np.testing.assert_allclose(now[new], prev[old], atol=1.0e-9, rtol=0.0)
        prev_fit = pd.read_csv(args.check / (t + "_fit.csv"))
        for key in ("initial", "fit", "gap", "max_gap", "ess", "mass_moved"):
            np.testing.assert_allclose(
                diagnostics.iloc[-1][key], prev_fit.iloc[0][key], atol=1.0e-9, rtol=0.0
            )
        print(t, "matched previous full ensemble", flush=True)
    scores.to_csv(args.output / (t + "_paired.csv"), index=False)
    diagnostics.to_csv(args.output / (t + "_fit.csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--contexts", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--check", type=Path, help="Optional previous reweighting aggregate directory"
    )
    parser.add_argument("tasks", nargs="+", choices=TASKS)
    args = parser.parse_args()
    args.model = "pathfm"
    args.n = 112
    args.output.mkdir(parents=True, exist_ok=True)
    for t in args.tasks:
        run(args, t)

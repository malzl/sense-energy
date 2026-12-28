"""Fit dependence using power means at several lags, without scoring the evaluation functionals."""

from pathlib import Path
import sys

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT.parent / "neural_load"))
sys.path.insert(0, str(ROOT.parent / "dependence"))
import prior
from joint_pool import *
from probes import probe, energy, NAMES
from variogram import variogram

SEEDS = (413, 103, 1709)


def transforms(a):
    s = [a] + [np.abs(a[..., k:] - a[..., :-k]) for k in (1, 2, 4)]
    return np.stack(
        [power for v in s for power in (np.sqrt(np.mean(v**2, -1)), np.mean(v**8, -1) ** 0.125)], -1
    )


def blockscore(panel, train, weekly):
    # For weekly panels reproduce the current model inputs with 96-row draws.
    meta, h, old, y = panel
    rng = np.random.default_rng(413 if train else 1709)
    chunks = []
    block = 96 if weekly else 256
    for lo in range(0, len(y), block):
        sl = slice(lo, lo + block)
        p = np.stack(list(candidates(h[sl], old[sl], rng)), 1)
        n = len(p)
        if lo == 0:
            np.testing.assert_array_equal(
                np.sort(p, 2), np.broadcast_to(np.sort(h[sl], 1)[:, None], p.shape)
            )
        cs = transforms(p) if train else probe(p)
        actual = transforms(y[sl]) if train else probe(y[sl])
        c = np.concatenate([targets(p), cs], axis=-1).transpose(0, 3, 1, 2)
        c = np.ascontiguousarray(c)
        c.sort(-1)
        o = np.concatenate([targets(y[sl]), actual], axis=1)
        Q = grams(c, o)
        np.testing.assert_allclose(
            Q.diagonal(axis1=-2, axis2=-1), crps(c, o[:, :, None]), atol=1.0e-9, rtol=0.0
        )
        extra = [energy(p, y[sl]), variogram(p, y[sl])]
        # Classical candidate summaries for the matched input control.
        avg = h[sl].mean(1)
        sd = h[sl].std(1)
        feat = [targets(avg), targets(sd), np.column_stack([sd.mean(1), sd.min(1), avg.min(1)])]
        # Power means as the only features for a second, label-independent model.
        moments = cs if train else transforms(p)
        feats2 = [
            transforms(avg),
            transforms(sd),
            moments.mean(2).reshape(n, -1),
            moments.std(2).reshape(n, -1),
        ]
        for x in (h[sl], old[sl]):
            f = targets(x)
            feat.extend((f.mean(1), f.std(1)))
        feat.extend((c[:, :3].mean(-1).reshape(n, -1), c[:, :3].std(-1).reshape(n, -1)))
        chunks.append(
            (
                np.column_stack(feat),
                np.column_stack(feats2),
                np.concatenate([Q, np.stack(extra, axis=1)], 1),
            )
        )
    x, x2, Q = [np.concatenate(z) for z in zip(*chunks)]

    def f(X):
        return np.column_stack([np.log1p(X), np.eye(7)[meta.week.to_numpy()]])

    return f(x), f(x2), Q


def panels(task, model):
    if model == "chronos":
        import chronos_control as cc

        return cc.panels(task, cc.pipeline())
    if model == "local":
        return prior.panels(task)
    res = []
    for part in ("train", "test"):
        m = pd.read_csv(LOCAL / task / part / "index.csv")
        ix = fit_indices(task, m) if part == "train" else np.arange(len(m))
        res.append(
            (
                m.iloc[ix].reset_index(drop=True),
                *(load(task, part, k)[ix] for k in ("daily", "alt", "y")),
            )
        )
    return res


def study(task, source):
    tr, te = panels(task, source)
    weekly = source != "archive"
    x, l, Q = blockscore(tr, True, weekly)
    x1, l1, R = blockscore(te, False, weekly)
    m = mass(tr[0])
    scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
    assert np.all(scale > 0)
    norm = Q / scale[None, :, None, None]
    multi = norm[:, 3:-2].mean(1)
    direct = norm[:, :3].mean(1)
    joint = norm[:, -2:].mean(1)

    def learned(a, X=x, H=x1):
        return np.mean([network(X, H, a, m, seed) for seed in SEEDS], axis=0)

    W = {
        "history": np.eye(len(PATS))[0][None, :].repeat(len(x1), axis=0),
        "direct": learned(direct),
        "nested": learned(joint),
        "separate": learned(multi),
        "fixed": learned(multi, l, l1),
        "moment_static": np.tile(solve(np.einsum("i,ijk->jk", m, multi)), (len(x1), 1)),
        "two_norms": learned(norm[:, 3:7].mean(1)),
        "second_only": learned(norm[:, 3:-2:2].mean(1)),
        "eighth_only": learned(norm[:, 4:-2:2].mean(1)),
    }
    data = {}
    for name, w in W.items():
        pred = np.einsum("ij,ihjk,ik->ih", w, R, w)
        data[name] = {
            metric: 100 * pred[:, j] for j, metric in enumerate(KEYS + NAMES + ("variogram",))
        }
        data[name]["scaled_mean"] = (pred[:, :3] / scale[None, :3]).mean(1)
        data[name]["energy_variogram_mean"] = (pred[:, -2:] / scale[None, -2:]).mean(1)
    labels = {
        "direct": "targets",
        "nested": "multivariate",
        "separate": "moments",
        "fixed": "moments_only",
    }
    d = comparisons(task, te[0], data, 14).replace({"method": labels, "ref": labels})
    d["skill"] = 100 * (1 - d["mean"] / d["ref_mean"])
    d["source"] = source
    if weekly:
        d["metric"] = d["metric"].replace({"peak_2h": "peak_14h", "ramp_2h": "ramp_14h"})
    d.to_csv(ROOT / (task + "_" + source + ".csv"), index=False)
    print(
        task,
        source,
        d.query(
            'ref=="history" and metric in ("scaled_mean","peak","total","ramp","energy_variogram_mean")'
        )
        .pivot(index="method", columns="metric", values="skill")
        .round(3)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    configure()
    for task in sys.argv[2:]:
        study(task, sys.argv[1])

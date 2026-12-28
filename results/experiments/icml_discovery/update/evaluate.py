"""Refit forecast updates on the pretest year. Report paired uncertainty over series and dates."""

from train import *
from pathlib import Path
import math

CACHE = Path(os.environ["RUN_CACHE"])


def means(f):
    return f["anchor"][:, :, 0]


def linear(t, f, wt, mode):
    p = []
    for j in range(NT):

        def design(d):
            if mode == "ols":
                return d["err"][:, j]
            return d["x"][:, j]

        x, h = design(t), design(f)
        mu = x.mean(0)
        sig = np.maximum(x.std(0), 0.0001)

        def reg(x):
            return np.c_[np.ones(len(x)), np.clip((x - mu) / sig, -8, 8)]

        g = reg(x)
        s = t["scale"][:, j, 0] if mode != "ols" else 1
        z = f["scale"][:, j] if mode != "ols" else 1
        a = (t["target"][:, j] - means(t)[:, j]) / s
        # Robust ridge avoids instability at spikes after near-zero readings.
        wt2 = wt if mode == "ols" else wt * s
        wt2 = wt2 / wt2.mean()
        w = g.T * wt2
        b = np.linalg.solve(
            w @ g + np.eye(g.shape[1]) * (len(g) * 0.01 if mode != "ols" else 1e-6), w @ a
        )
        if mode != "ols":
            for _ in range(6):
                w = g.T * (wt2 * np.minimum(1, 1.35 / np.maximum(np.abs(a - g @ b), 1.0e-6)))
                b = np.linalg.solve(w @ g + np.eye(g.shape[1]) * len(g) * 0.01, w @ a)
        res = a - g @ b
        idx = res.argsort()
        cum = wt2[idx].cumsum()
        q = np.interp(TAU * cum[-1], cum, res[idx])
        p.append(means(f)[:, j, None] + z * ((reg(h) @ b)[:, None] + q))
    return np.stack(p, 1)


def enkf(task, part):
    meta, y, p = profiles(task, part)
    preds = []
    freq = y.shape[1] // 24
    for o in ORIGINS:
        end = o * freq
        x = p[:, :, end - 4 * freq : end]
        xc = x - x.mean(1, keepdims=True)
        lhs = xc.transpose(0, 2, 1) @ xc / 27
        # Diagonal shrinkage of the covariance in the assimilation window.
        idx = np.arange(x.shape[-1])
        lhs[:, idx, idx] += lhs[:, idx, idx] * 0.2 + 1e-6
        solve = np.linalg.solve(lhs, (y[:, None, end - 4 * freq : end] - x).transpose(0, 2, 1))
        for h in LEADS:
            v = p[:, :, end + h * freq - 1]
            cross = ((v - v.mean(1, keepdims=True))[:, None, :] @ xc) / 27
            preds.append(v + (cross @ solve)[:, 0])
    return np.stack(preds, 1)


def trained(f, task, mode):
    return [
        load_predict(
            torch.load(CACHE / f"{task}_{mode}_{s}.pt", map_location="cpu", weights_only=True), f
        )
        for s in SEEDS
    ]


def score_set(task, part="test", extra=False):
    m, tr, va, elig = trainidx(task)
    _, t = dataset(task, "train")
    if part == "test":
        meta, f = dataset(task, part)
    else:
        raise ValueError(part)
    t = {k: v[elig] for k, v in t.items()}
    y = f["target"]
    store = {}

    def add(name, pred):
        store[name] = score(pred, y)
        print(task, name, round((store[name]["crps"] * weights(meta)).mean(), 5), flush=True)

    add("issued", f["prior"])
    add("persistence", f["last"])
    add("carry", f["prior"] + f["err"])
    add("enkf", enkf(task, part))
    for mode in ("ols", "ridge"):
        add(mode, linear(t, f, weights(m.iloc[elig]), mode))
    for mode in MODELS:
        preds = trained(f, task, mode)
        add(mode, np.mean(preds, 0))
        single = [score(v, y) for v in preds]
        store[mode + "_individual"] = {k: np.mean([s[k] for s in single], 0) for k in single[0]}
    if task != "electricity":
        for mode in ("transport", "residual", "levels"):
            add("portugal_" + mode, np.mean(trained(f, "electricity", mode), 0))
    refs = ["issued", "ols", "ridge", "levels", "residual", "transport"]
    if extra:
        for mode in ("raw", "x"):
            fn = CACHE / f"{task}_tree_{mode}.npy"
            if fn.is_file():
                add("tree_" + mode, np.load(fn))
                refs.append("tree_" + mode)
    out = "scores/" + task + ".csv"
    tab = summarize(task, meta, store, out, refs)
    return tab


if __name__ == "__main__":
    configure()
    for task in sys.argv[1:]:
        score_set(task, extra=True)

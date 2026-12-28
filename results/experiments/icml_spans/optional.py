"""One forecast supports a continuum of costs. All data stay local except aggregate scores."""

import sys

import numpy as np
import pandas as pd
import torch
from data import LOCAL, OUT, load
from fit import predict
from peak_spans import STEP, B, H, T, gap, recover
from score import SEEDS, K, integral, mix, summarize, wins


def performance(values, true):
    out = {}
    for k in K:
        for i in [0, 1, 3]:
            v = values[k][:, i].astype("float64")
            y = true[k][:, i]
            r = wins(v, y)
            r2 = wins(v, y * y)
            selected = v.max(1)
            assert selected.min() >= -1.0e-6 and selected.max() <= 1.00001
            oracle = y.max(1)
            regret = 0.5 * oracle**2 - (selected * r - 0.5 * selected**2)
            loc = 0.5 * (oracle**2 - r2)
            err = 0.5 * (r2 - 2 * r * selected + selected**2)
            assert min(loc.min(), err.min()) > -1e-8
            np.testing.assert_allclose(regret, loc + err, atol=1.0e-9)
            one = {
                "use": r,
                "net": selected * r - 0.5 * selected**2,
                "regret": regret,
                "location": loc,
                "error": err,
                "optimism": selected - r,
            }
            for tag, a in one.items():
                out[tag] = out.get(tag, 0.0) + 100 * a / 9
    return out


def run(d):
    m = pd.read_csv(LOCAL / d / "test" / "index.csv")
    y = load(d, "test", "y")
    true = {
        k: np.minimum(gap(y, k)[:, None, :] / (STEP * np.arange(1, 5)[None, :, None]), 1) for k in K
    }
    h = np.load(LOCAL / d / "ranks.npz")
    hist = integral({k: h["s" + str(k)] for k in K})
    x = load(d, "test", "x")
    r = {"history": performance(hist, true), "hindsight": performance(true, true)}
    for kind in ["value", "survival", "separate", "nested"]:
        seedrows = []
        for seed in SEEDS:
            p = predict(d, kind, seed, 100, x)
            if kind in ["value", "survival"]:
                v = {k: p.reshape(-1, B, H, T)[:, :, k - 1, : T - k + 1] for k in K}
                if kind == "survival":
                    v = integral({k: np.sort(u, axis=1)[:, ::-1] for k, u in v.items()})
            else:
                v = {k: recover(p, k) for k in K}
            seedrows.append(performance(mix(v, hist), true))
            del p, v
        r[kind + "_mix"] = {
            metric: np.mean([s[metric] for s in seedrows], 0) for metric in seedrows[0]
        }
    tab = summarize(m, r)
    base = pd.read_csv(OUT / f"{d}_{d}_100_413-103-1709.csv")
    for name in r:  # noqa: B007 - used in the two pandas expressions below
        expected = base.query("ref=='history' and method==@name and metric=='nine'")["mean"].item()
        value = tab.query("ref=='history' and method==@name and metric=='use'")["mean"].item()
        np.testing.assert_allclose(value, expected, rtol=0, atol=1e-5)
    tab.to_csv(OUT / (d + "_optional.csv"), index=False)
    print(
        d,
        tab.query('ref=="history"')
        .pivot(index="method", columns="metric", values="mean")
        .round(5)
        .to_string(),
        flush=True,
    )
    print(
        tab.query("method=='nested_mix' and metric=='net'").round(5).to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    for d in sys.argv[1:]:
        run(d)

"""Isolate the decision objective by keeping all historical forecast trajectories fixed."""

import sys

import numpy as np
import pandas as pd
from data import LOCAL, OUT, load
from peak_spans import STEP, T, gap
from score import K, integral, summarize, wins


def hits(x, k):
    ties = x == x.max(-1, keepdims=True)
    time = ties / ties.sum(-1, keepdims=True)
    if time.ndim == 3:
        time = time.mean(1)
    return np.lib.stride_tricks.sliding_window_view(time, k, axis=1).sum(-1)


def run(domain):
    meta = pd.read_csv(LOCAL / domain / "test" / "index.csv")
    raw = load(domain, "test", "y")
    paths = load(domain, "test", "daily")
    hist = np.load(LOCAL / domain / "ranks.npz")
    tab = integral({k: hist["s" + str(k)] for k in K})
    output = {n: {} for n in ("history", "timing", "timing_value_ties", "hindsight")}
    for k in K:
        q = hits(paths, k)
        obs = hits(raw, k)
        g = gap(raw, k)
        for i in [0, 1, 3]:
            frac = np.minimum(1, g / (STEP * (i + 1)))
            v = tab[k][:, i]
            timed = np.where(np.isclose(q, q.max(1, keepdims=True), rtol=0, atol=1e-12), v, -1.0)
            for name, obj in [
                ("history", v),
                ("timing", q),
                ("timing_value_ties", timed),
                ("hindsight", frac),
            ]:
                vals = output[name]
                for measure, outcome in [("hit", obs), ("reduction", frac)]:
                    a = wins(obj, outcome) * 100
                    tag = measure + "_" + str(k * 24 // T) + "h_" + str(5 * (i + 1))
                    vals[tag] = a
                    vals[measure] = vals.get(measure, 0) + a / 9
    df = summarize(meta, output)
    df.to_csv(OUT / (domain + "_timing.csv"), index=False)
    print(
        domain,
        df.query("ref=='history' and metric in ('hit','reduction','reduction_4h_10')")
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    for domain in sys.argv[1:]:
        run(domain)

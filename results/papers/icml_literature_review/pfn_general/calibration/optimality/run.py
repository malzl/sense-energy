"""Run in the existing checkout. The only persisted outputs are per-source summaries."""

import os
import sys
import time
from pathlib import Path

os.environ.update(
    CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
)
import numpy as np
import pandas as pd
from certificate import lower, objective, pairwise

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from combine_paths import assign, crps, exact
from streams import hospital, public, quantiles


def run(g):
    x = g["path"]
    n = x.shape[1]
    sel = g["subset"]
    y = g["y"][sel]
    q = quantiles(g["q"][sel], n)[:, :, : y.shape[1]]
    ordinary = assign(x, q)
    base = exact(x, q)
    one = pairwise(x, base)
    two = pairwise(x, one)
    lo = lower(x, q, two)
    costs = np.stack([objective(x, d) for d in [ordinary, base, one, two]], 1)
    costs = np.maximum(costs, 0.0)
    assert np.all(np.diff(costs, axis=1) <= 1e-8 * np.maximum(1, costs[:, :-1]))
    assert np.all(lo[64] <= costs[:, -1] + 1.0e-7 * np.maximum(1, costs[:, -1]))

    def ramp(z):
        return np.abs(np.diff(z, axis=-1)).max(-1, keepdims=True)

    def score(p):
        if g["source"] == "SENSE":
            p = p.clip(min=0)
        return crps(ramp(p), ramp(y)).mean()

    s = np.array([score(p) for p in (ordinary, base, one, two)])
    den = costs[:, -1].clip(min=1.0e-20)
    out = {}
    for k, z in lo.items():
        out["shortfall" + str(k)] = 100 * np.maximum(0, (den - z) / den)
    out["drop"] = 100 * (costs[:, 1] - costs[:, 3]) / costs[:, 1].clip(min=1.0e-20)
    out["gap_before"] = 100 * (costs[:, 1] - lo[64]) / costs[:, 1].clip(min=1.0e-20)
    out["closed"] = np.isclose(costs[:, 3], lo[64], rtol=1.0e-7, atol=1.0e-14)
    out["n"] = n
    return pd.DataFrame(out), s


def main():
    report = []
    for source in [public, hospital]:
        t = time.monotonic()
        results = []
        for i, g in enumerate(source()):
            results.append(run(g))
            if i % 10 == 0:
                print(source.__name__, i, round(time.monotonic() - t, 2), flush=True)
        scores = np.stack([r[1] for r in results])
        assert (scores > 0).all()
        tab = pd.concat([r[0] for r in results])
        row = dict(
            dataset=source.__name__,
            cases=len(tab),
            units=len(scores),
            members=tab.n.iloc[0],
            improved=int((tab["drop"] > 1.0e-7).sum()),
            closed=int(tab.closed.sum()),
        )
        for k in ["shortfall0", "shortfall8", "shortfall64", "gap_before", "drop"]:
            row[k + "_median"] = tab[k].median()
            row[k + "_p90"] = tab[k].quantile(0.90)
        for k, title in enumerate(["rank", "base", "one", "two"]):
            row[title + "_vs_base"] = 100 * (1 - np.exp(np.log(scores[:, k] / scores[:, 1]).mean()))
        row["wins"] = int((scores[:, 3] < scores[:, 1] - 1.0e-12).sum())
        report.append(row)
        print(row, flush=True)
    pd.DataFrame(report).to_csv(
        Path(__file__).with_name("diagnostic.csv"), index=False, float_format="%.7f"
    )


if __name__ == "__main__":
    main()

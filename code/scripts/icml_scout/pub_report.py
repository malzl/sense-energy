"""Public pilot: ratios of the six fps-bench losses to Seasonal Naive, by coupling, and paired task-level contrasts.

    .venv/bin/python code/scripts/icml_scout/pub_report.py

Seasonal Naive losses and the published PathFM-300M losses are read from the public PathFM repository files
(protocols/fps-seasonal-naive.csv and evidence/c300/fps.csv). Our rows use up to 256 items x windows per task
(evenly spaced) and items with complete truth only, so the comparison with the published row is indicative.
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

EXT = "/tmp/claude-1018/s/533246995823/scratchpad/ext/PathFM"
M = ["es", "des", "vs05", "cumsum_crps", "max_crps", "fpt_crps"]


def main(family="base"):
    ref = pd.read_csv(f"{EXT}/src/pathfm/benchmarks/protocols/fps-seasonal-naive.csv").set_index(
        "task_name"
    )
    pfm = pd.read_csv(f"{EXT}/evidence/c300/fps.csv").set_index("task_name")
    rows, horizons = [], {}
    for f in sorted(glob.glob(f"results/experiments/icml_scout/public/scores_{family}/*.csv")):
        task = os.path.basename(f)[:-4].replace("__", "/")
        d = pd.read_csv(f)
        horizons[task] = int(
            np.load(f"results/experiments/icml_scout/public/data/{os.path.basename(f)[:-4]}.npz")[
                "horizon"
            ]
        )
        m = d.groupby(["method", "window"])[M].mean().groupby("method").mean()
        r = (m / ref.loc[task, M]).clip(0.01, 100)
        r["task"] = task
        rows.append(r.reset_index())
        if task in pfm.index:
            p = (pfm.loc[[task], M] / ref.loc[task, M]).clip(0.01, 100)
            p["method"], p["task"] = "pathfm_300m_published", task
            rows.append(p.reset_index(drop=True))
    r = pd.concat(rows, ignore_index=True)
    r["horizon"] = r.task.map(horizons)
    r.to_csv(f"results/experiments/icml_scout/public/ratios_{family}.csv", index=False)
    pd.set_option("display.width", 220)
    order = [
        "independent",
        "comonotone",
        "baron",
        "asktwice",
        "pathfm_300m_published",
        "implied_ar",
        "tomo",
        "recon",
        "recon_diff",
    ]

    def table(sub, label):
        g = sub.groupby("method")[M].agg(lambda x: np.exp(np.log(x).mean()))
        g["skill"] = 1 - np.exp(np.log(sub.set_index("method")[M]).groupby("method").mean().mean(1))
        print(
            f"\n{label}: {sub.task.nunique()} tasks; geometric-mean ratio to Seasonal Naive (lower is better), skill = 1 - overall"
        )
        print(g.reindex([o for o in order if o in g.index]).round(4).to_string())

    table(r, "All tasks so far")
    table(r[r.horizon >= 24], "Horizon of 24 steps or more")
    table(r[r.horizon < 24], "Horizon below 24 steps")
    # paired contrasts over tasks: mean log ratio of losses, bootstrap over tasks
    rng = np.random.default_rng(0)
    wide = r.pivot(index="task", columns="method", values=M)
    print(
        "\nPaired contrasts over tasks (relative change of the geometric-mean loss, %; 95% bootstrap over tasks)"
    )
    for a, b in (
        ("recon", "baron"),
        ("recon", "asktwice"),
        ("recon_diff", "asktwice"),
        ("tomo", "baron"),
        ("recon", "pathfm_300m_published"),
        ("asktwice", "baron"),
    ):
        out = []
        for m in M + ["all"]:
            if m == "all":
                d = np.log(wide.xs(a, axis=1, level=1)[M]).mean(1) - np.log(
                    wide.xs(b, axis=1, level=1)[M]
                ).mean(1)
            else:
                d = np.log(wide[(m, a)]) - np.log(wide[(m, b)])
            d = d.dropna().to_numpy()
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            lo, hi = np.quantile(bs, [0.025, 0.975])
            out.append(
                f"{m} {100 * (np.exp(d.mean()) - 1):+.1f} ({100 * (np.exp(lo) - 1):+.1f} to {100 * (np.exp(hi) - 1):+.1f})"
            )
        print(f"{a} vs {b}: " + "; ".join(out))


if __name__ == "__main__":
    main(*sys.argv[1:])

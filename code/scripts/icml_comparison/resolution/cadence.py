"""Coarse and fine observations for each matched subset of sources."""

from itertools import product

import numpy as np
import pandas as pd
from aggregate_resolution import DEST, PUBLIC, gain
from paired import CADENCES, METRICS


def comparisons():
    original = pd.read_csv(DEST / "scores.csv")
    d = original[(original.source != "sense") & (original.members == 32)]
    assert d.engine.nunique() == 3
    d = d.set_index(["source", "minutes", "name"])
    rows = []
    for minutes in (30, 15, 5):
        common = [x for x in PUBLIC if minutes in CADENCES[x]]
        n = len(common)
        weights = np.asarray(list(product(range(n), repeat=n)))
        for metric in METRICS:
            for name in [
                "base.native",
                "base.native_group",
                "base.block",
                "base.block_group",
                "timestral.block",
                "timestral.block_group",
                "timesfm.block",
                "timesfm.block_group",
            ]:
                x = d[metric].unstack("name")
                c = np.log(x[name] / x["base.pathfm"]).unstack("minutes").loc[common]
                coarse = c[60].to_numpy()
                fine = c[minutes].to_numpy()
                g0, g1 = gain(coarse.mean()), gain(fine.mean())
                dc = gain(fine[weights].mean(1)) - gain(coarse[weights].mean(1))
                lo, hi = np.percentile(dc, [2.5, 97.5], method="inverted_cdf")
                rows.append(
                    dict(
                        minutes=minutes,
                        n=n,
                        metric=metric,
                        method=name,
                        hour=g0,
                        fine=g1,
                        delta=g1 - g0,
                        wins=(fine < 0).sum(),
                        stronger=(fine < coarse).sum(),
                        delta_lo=lo,
                        delta_hi=hi,
                        sources=" ".join(common),
                    )
                )
    z = pd.DataFrame(rows)
    z.to_csv(DEST / "cadence.csv", index=False)
    print(
        z[(z.metric == "ramp") & ~z.method.str.endswith("_group")].round(2).to_string(index=False)
    )


if __name__ == "__main__":
    comparisons()

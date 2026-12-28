"""Check influential tasks, direct targets and paired subhourly comparisons."""

import re

import numpy as np
import pandas as pd
from aggregate import OUT
from panel import EXTRA


def source(s):
    return re.sub(r"_\d+[A-Z]$", "", s.split("__")[0])


def compare(group, metric, x, a, b):
    v = np.log(x[a] / x[b])
    tags = np.array([source(s) for s in x.index])
    tags, ix = np.unique(tags, return_inverse=True)
    # Paired dataset bootstrap with all resolutions retained for each dataset.
    rng = np.random.default_rng(90551)
    w = rng.multinomial(len(tags), np.ones(len(tags)) / len(tags), 3999)[:, ix]
    z = 100 * (1 - np.exp((w / w.sum(axis=1, keepdims=True)) @ v.to_numpy()))
    lo, hi = np.percentile(z, [2.5, 97.5])
    return dict(
        sample=group,
        metric=metric,
        method=a,
        ref=b,
        n=len(v),
        gain=100 * (1 - np.exp(v.mean())),
        lo=lo,
        hi=hi,
        wins=(v < 0).sum(),
        median=100 * (1 - np.exp(v.median())),
        sources=len(tags),
    )


def main():
    c = pd.read_csv(OUT / "cadence.csv")
    assert set(c.source) == set(EXTRA) and c.groupby("source").cases.first().sum() == 2439
    d = pd.read_csv(OUT / "public.csv")
    d = d[d.name.str.startswith("base.")].copy()
    d["method"] = d.name.str.removeprefix("base.")
    e = d[d.source.str.contains(r"_\d+T$")]
    assert e.source.nunique() == 4
    rows = []
    for group, s in [("original", d), ("minute_pilot", e), ("minute_followup", c)]:
        for metric in ["step", "peak", "total", "ramp", "passage"]:
            x = s.pivot(index="source", columns="method", values=metric)
            for ref in ["pathfm", "asktwice_rank", "recon", "direct_native"]:
                if ref in x and x[ref].notna().all():
                    rows.append(compare(group, metric, x, "recon_increment", ref))
            if x.direct_native.notna().all():
                rows.append(compare(group, metric, x, "direct_native", "pathfm"))
            if group == "original" and metric == "ramp":
                rows.append(
                    compare(
                        "without_ercot_hourly",
                        metric,
                        x.drop("ercot_1H"),
                        "recon_increment",
                        "recon",
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "sensitivity.csv", index=False)
    print(out[out.metric == "ramp"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

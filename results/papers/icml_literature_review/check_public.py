"""Audit relative performance on saved local public benchmark items."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

src = Path("results/experiments/icml_scout/public")
loss = ["es", "des", "vs05", "cumsum_crps", "max_crps", "fpt_crps"]
rows = []
n = 0
total = 0
for f in sorted((src / "scores_base").glob("*.csv")):
    dat = pd.read_csv(f)
    with np.load(src / "data" / (f.stem + ".npz")) as file:
        total += len(file["y"])
    assert not dat.duplicated(["method", "item", "window"]).any()
    assert dat.groupby(["item", "window"]).method.nunique().min() == dat.method.nunique()
    n += len(dat[dat.method == "recon"])
    ratios = dat.groupby(["method", "window"])[loss].mean().groupby("method").mean()
    assert np.isfinite(ratios.values).all() and (ratios > 0).all().all()
    ratios["task"] = f.stem
    ratios["source"] = re.sub(r"_\d+[A-Z]+$", "", f.stem.split("__")[0])
    rows.append(ratios.reset_index())
results = pd.concat(rows)
print(
    "tasks, families, selected and available item-windows",
    len(rows),
    results.source.nunique(),
    n,
    total,
)
s = np.log(results.set_index(["method", "task", "source"])[loss])


def gain(x):
    return 100 * (1 - np.exp(x))


for method, ref in [
    ("recon", "baron"),
    ("recon", "asktwice"),
    ("recon", "implied_ar"),
    ("recon_diff", "asktwice"),
]:
    d = s.loc[method] - s.loc[ref]
    print(
        method,
        ref,
        "all six",
        gain(d.values.mean()),
        "energy/difference/variogram",
        gain(d[loss[:3]].values.mean()),
    )
    print("losses", gain(d.mean()).round(2).to_dict())
    a = d.max_crps
    print(
        "peak median",
        gain(a.median()),
        "improve",
        sum(a < 0),
        "fraction of log improvement due to sum, max and first passage",
        d[loss[3:]].values.sum() / d.values.sum(),
    )
    z = a.index.get_level_values("source").isin(["LOOP_SEATTLE", "SZ_TAXI", "solar"])
    print(
        "contribution from selected three families",
        a[z].sum() / a.sum(),
        "remaining peak gain",
        gain(a[~z].mean()),
    )
    family = d.groupby("source").mean()
    arr = np.stack([family.max_crps, family.mean(axis=1)], 1)
    rng = np.random.default_rng(42)
    boot = gain(arr[rng.integers(len(arr), size=(10000, len(arr)))].mean(axis=1))
    print("family mean peak,six", gain(arr.mean(0)), np.percentile(boot, [2.5, 97.5], axis=0))

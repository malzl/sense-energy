"""What does an incompatible pair tell us about the value of reconciliation?
Run with .venv/bin/python -B from the repository root. Read only.
"""

import numpy as np
import pandas as pd
from check_pair import CACHE, HOSPITAL, gap, levels

roster = pd.read_csv(HOSPITAL / "roster.csv").set_index("j")
y = np.load(HOSPITAL / "panel.npz")["y"]
for model, tag in [("base", "full"), ("large", "sub")]:
    folder = CACHE / (model + "_c8192_test")
    cases = pd.read_parquet(folder / "cases.parquet")
    scores = pd.read_parquet(CACHE.parent / f"scores_variants_{model}_c8192_test_{tag}.parquet")
    p = levels(np.load(folder / "levels.npy"))
    m = levels(np.load(folder / "agg_levels.npy"))
    scales = cases.j.map(roster.scale_kwh).to_numpy()
    idx = cases["first"].to_numpy()[:, None] + np.arange(48)
    complete = np.isfinite(y[idx, cases.j.to_numpy()[:, None]]).all(1)
    elev = []
    for part in sorted(folder.glob("part_*.npz")):
        start = int(part.stem.split("_")[-1])
        with np.load(part) as data:
            q = data["q"]
            a = data["agg"][:, :47]
        assert (np.diff(q, axis=-1) >= 0).all() and (np.diff(a, axis=-1) >= 0).all()
        single = np.concatenate([q[:, :-1], q[:, 1:]], axis=-1)
        extremes = np.concatenate([a[:, :, 1], a[:, :, 2]], axis=-1)
        e = 0.01 * scales[start : start + len(q), None]
        diff = np.maximum(gap(single, p, extremes, m, e), gap(extremes, m, single, p, e))
        elev.append(diff)
    G = np.concatenate(elev)
    print(
        model,
        "complete days",
        complete.sum(),
        "violating pairs",
        np.mean(G[complete] > 0),
        "violating days",
        np.mean(G[complete].max(1) > 0),
        flush=True,
    )
    # Explore severity at a given site. The same sites contribute to each stratum.
    counts = (G > 0).sum(axis=1)
    metrics = ["peak", "ramp", "shaved", "broad", "step_crps"]
    vals = scores.set_index(["method", "case"])[metrics]
    new = vals.loc["recon"].sort_index()
    old = vals.loc["tomo"].loc[new.index]
    sites = cases.loc[new.index, "j"].to_numpy()
    cnt = counts[new.index]
    groups = [cnt == 0, (cnt >= 1) & (cnt < 10), cnt >= 10]
    common = set.intersection(*[set(sites[gr]) for gr in groups])
    print("sites with 3 groups", len(common))
    for group in groups:
        take = group & np.isin(sites, list(common))

        def avg(df):
            return df.iloc[take].groupby(sites[take]).mean().mean()

        print(
            "N",
            take.sum(),
            "relative difference vs same path reordering",
            ((avg(new) / avg(old) - 1) * 100).round(2).to_dict(),
            flush=True,
        )

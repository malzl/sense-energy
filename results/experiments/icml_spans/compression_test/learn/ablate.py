"""Remove the compressed features from an otherwise identical refit.
Use the validation configuration chosen for the augmented span model.
The raw-only model does not get its own selection in this secondary diagnostic.
"""

import compare as c
import numpy as np
import pandas as pd
from compare import task, OUT, SEEDS, load, sel


def ablate(f):
    aug = f["augmented"]
    raw = aug.clone()
    # Six time harmonics, seven weekday indicators, 35 derived channels, 30 raw channels.
    assert aug.shape[1] == 78
    assert (f["compact"][:, 48:] == 0).all()
    raw[:, 13:48] = 0
    return {"augmented": aug, "raw": raw}


if __name__ == "__main__":
    sel.configure()
    rule = (
        pd.read_csv(OUT / "selected.csv").query("input=='augmented' and loss=='separate'").iloc[0]
    )
    meta, tr, va = c.split(task)
    idx = c.fit_indices(task, meta)
    c.choice = {(name, "separate"): rule for name in ["raw", "augmented"]}
    _, f, _, _, _ = c.make("train", idx)
    c.xt = ablate(f)
    c.labels_by_loss = {"separate": c.build_targets(load(task, "train", "label")[idx], "separate")}
    c.me, f, c.he, c.te, y = c.make("test", np.arange(len(load(task, "test", "y"))))
    c.realised = c.budget.reductions(y)
    c.xe = ablate(f)
    jobs = [(nm, "separate", s) for s in SEEDS for nm in ["raw", "augmented"]]
    res = c.run(jobs)
    data = {"history": c.assess(c.he)}
    for nm in ["raw", "augmented"]:
        rows = sorted([row for row in res if row[0] == nm], key=lambda row: row[2])
        for pos, suffix in [(3, ""), (4, "_alone")]:
            data[nm + suffix] = c.average([r[pos] for r in rows])
    parts = []
    for ref in ["raw", "raw_alone"]:
        one = dict(data)
        one["direct"] = one.pop(ref)
        df = c.comparisons(task, c.me, one, 14)
        df = df.loc[(df["ref"] == "direct") | ((df["ref"] == "history") & (ref == "raw"))].replace(
            {"direct": ref}
        )
        parts.append(df)
    tab = pd.concat(parts, ignore_index=True)
    tab.to_csv(OUT / "ablation.csv", index=False)
    print(
        tab.query("metric=='nine' and method=='augmented' and ref=='raw'")[
            ["mean", "ref_mean", "diff", "low", "high"]
        ].to_string(index=False),
        flush=True,
    )
    print("finished", task, flush=True)

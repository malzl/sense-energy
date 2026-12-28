"""Estimate how much the value changes when one input is offered more often.
The only fit used to predict the change is the 50 percent fit. Other rows test it.
"""

import numpy as np
import pandas as pd
from analyse import NAMES, OUT, gain, get, paired


def projected(cell, p):
    scores = np.array([1 - p, p]) @ cell
    return 100 * (1 - scores[1] / scores[0])


def measures(d, ch):
    a = d["c" + ("2" if ch == "1" else "1")]
    b = d["c12"]
    means = np.array([gain(a[d["fold"] == f], b[d["fold"] == f]) for f in range(3)])
    z = d["mask"][:, int(ch) - 1]
    assert np.all(d["mask"][:, 2 - int(ch)])
    raw = np.stack([a[d["fold"] == 0], b[d["fold"] == 0]], 1).astype(float)
    if z.all():
        return means, 1, None
    table = np.array([raw[~z].mean(0), raw[z].mean(0)])
    np.testing.assert_allclose(projected(table, z.mean()), means[0])
    return means, z.mean(), table


def run():
    rows = []
    for base in sorted(OUT.glob("*_direct_12_?50_*.npz")):
        if "partial" in base.name:
            continue
        ds, seed, family, _, chars, kind, epoch, lr, budget = base.stem.split("_")
        code = kind[0]
        ch = {"r": "1", "z": "2"}[code]
        d = get(base)
        m, r, cell = measures(d, ch)
        for setting in (code + "30", code + "50", "11"):
            newpath = base.with_name(base.name.replace("_" + kind + "_", "_" + setting + "_"))
            if not newpath.exists():
                continue
            v = get(newpath)
            paired(d, v)
            t, f, observed = measures(v, ch)
            pred = projected(cell, f) - projected(cell, 0.5)
            shift = (t[0] - t[2]) - (m[0] - m[2])
            row = dict(
                dataset=ds,
                seed=int(seed),
                family=family,
                epoch=int(epoch),
                covariate=NAMES[ds][ch],
                channel=ch,
                setting=setting,
                share=f,
                training=t[0],
                excluded=t[1],
                later=t[2],
                prediction=pred,
                gap=t[0] - t[2],
                gap_excluded=t[0] - t[1],
                gap_change=shift,
                predict_change=projected(cell, f) - projected(cell, r),
                half=projected(cell, 0.5),
                from_off=projected(cell, 0),
                from_on=projected(cell, 1),
            )
            rows.append(row)
    frame = pd.DataFrame(rows)
    if len(frame):
        frame.to_csv(OUT / "exposure.csv", index=False)
    return frame


if __name__ == "__main__":
    df = run()
    if not df.empty:
        print(
            df.query("epoch==16")
            .groupby(["dataset", "channel", "setting"])[
                ["share", "training", "excluded", "later", "prediction", "gap", "gap_change"]
            ]
            .mean()
            .round(3)
        )

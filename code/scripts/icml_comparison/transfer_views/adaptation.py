"""Paired comparisons under a common epoch budget, scored on withheld earlier records."""

from transfer import ug as grid, OUT, np
from transfer_estimates import weighted
from grid_summary import metadata
import pandas as pd


def get(source, name, exponent, meta):
    arms = []
    for arm in ["all_leads", "late"]:
        t = h = 0
        for i, (tr, va, te) in enumerate(meta.masks):
            if name in ["rank2", "rank32"]:
                with np.load(OUT / "rank" / f"{source}_{int(name[4:])}_{arm}_{i}.npz") as f:
                    assert np.array_equal(f["test"], te) and np.array_equal(f["train"], tr)
                    p = f["cr"].astype(float)
            else:
                with np.load(grid.pathof(name, source, i, arm, "flat")) as f:
                    p = f["cr"][grid.RATES.index(exponent), grid.EPOCHS.index(8)].astype(float)
            assert np.isfinite(p).all()
            t += p * tr[:, None] / 3
            h += p * te[:, None]
        arms.append((t, h))
    return np.column_stack([*arms[0], arms[1][1][:, 1]])


def metrics(x):
    er, mr, ew, mw, ms = x.T
    return {
        "loss": ew,
        "joint_loss": (ew + mw) / 2,
        "retrain": 100 * (mw - ms) / ew,
        "reuse": 100 * ((ew - er) - (mw - mr)) / ew,
        "gap": 100 * (mr / er - mw / ew),
    }


def run():
    rows = []
    for src in grid.SOURCES:
        m = metadata(src)
        views = [
            (name, e) for name in ["bolt_tiny", "bolt_mini", "c2", "c2_lora"] for e in [6, 5, 4, 3]
        ] + [("rank2", 4), ("rank32", 4)]
        out = {}
        for name, e in views:
            v = get(src, name, e, m)
            out[name, e] = metrics(np.vstack((v.mean(0), weighted(m.g, m.d, v))))
        for a, b in [("rank2", "c2_lora"), ("rank32", "c2_lora")]:
            out[a + "_minus_8", 4] = {k: v - out[b, 4][k] for k, v in out[a, 4].items()}
        for (name, e), q in out.items():
            for kind, j in q.items():
                rows.append([src, name, 10.0**-e, kind, j[0], *np.percentile(j[1:], [2.5, 97.5])])
    pd.DataFrame(rows, columns="source model rate metric value lo hi".split()).to_csv(
        OUT / "adaptation.csv", index=False
    )


if __name__ == "__main__":
    run()

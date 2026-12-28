"""Reconstruct selected scalar forecasts from earlier years and audit compatibility."""

from check import ROOT, CACHE, study
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, str(ROOT.parent / "budget_controls"))
import paired
from repair import cached, mass, configure
from moments import panels
import weekly_controls as wc


def clinical(task):
    source = "archive" if task == "nhs" else "chronos"
    if source == "archive":
        tr, te = panels(task, source)
    else:
        tr, te = [
            (m, h, np.load(CACHE / f"{source}_{task}_{part}_other.npy"), y)
            for part, (m, h, y) in zip(("train", "test"), cached(task, source), strict=True)
        ]
    q = pd.read_csv(ROOT.parent / "clinical_weekly" / f"{task}_validation.csv")
    choice = q.loc[q.scalar, "method"].item()
    fn = CACHE / f"{task}_scalar_cdf.npz"
    if not fn.exists():
        a, t, x, Q, _ = wc.design(tr, True)
        b, z, x1, *_ = wc.design(te, False)
        m = mass(tr[0])
        scale = np.einsum("i,ih->h", m, Q[:, :, 0, 0])
        scores = np.load(CACHE / f"{task}_baselines.npz")
        x, p = paired.scalar_knots(
            choice,
            (a[:, 2:3], t[:, 2:3], x),
            (b[:, 2:3], z[:, 2:3], x1),
            scale[2:3],
            m,
            100 * scores["scalar"],
        )
        print(task, choice, len(x), flush=True)
        np.savez(fn, x=x, p=p)
    study(task, source)


if __name__ == "__main__":
    configure()
    for task in sys.argv[1:]:
        clinical(task)

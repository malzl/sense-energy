"""In-sample gaps and accuracy on later dates for the two extra training schedules.

Losses, resampling weights, intervals and the checkpoint rule are those of the published table.
All schedules of one model and dataset share the resampling weights, so contrasts are paired.
Reported quantities, fixed before any of the new fits existed:

  primary    in-sample gap of each new schedule at the epoch chosen by validation
  secondary  absolute gap minus that of the single-origin and of the alternating schedule,
             the gap after 16 epochs, and on later dates the benefit of updating and the CRPS
             at both origins relative to training at the earlier origin only

    python arms_summary.py --check                 # saved schedules only, compared with estimates.csv
    python arms_summary.py --dest arms.csv         # all four schedules
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from arms import DEST, NEW, saved
from panels import NOTE, SOURCES, fit, tr
from domain_scores import MODELS, stats
from dual_stats import boot, record, summarise
from report import pct

COLUMNS = "model source stage arm metric value lo hi min_run max_run".split()


def load(name, src, arm, n, l):
    """Per repetition and target: in-sample and held-out loss at both origins, and later losses."""
    with np.load(saved(f"{name}-{src}-base.npz")) as f:
        base = f["cr"]
    earlier, later = np.zeros((4, 2, n, 4)), np.zeros((4, l, 2))
    for r in range(4):
        for i in range(5):
            split = tr.split(n, r, i)
            file = f"{name}-{src}-{r}-{i}-{arm}.npz"
            with np.load(DEST / file if arm in NEW else saved(file)) as f:
                for key, want in zip(("train", "val", "test", "seed", "epochs"), (*split, fit.EPOCHS), strict=True):
                    np.testing.assert_array_equal(f[key], want)
                cr, best = f["cr"].astype(float), int(f["best"])
                assert cr.shape == (len(fit.EPOCHS), n, 2) and np.isfinite(cr).all()
                np.testing.assert_allclose(cr[0], base, rtol=2e-5, atol=2e-5)
                assert best == np.argmin([f["cr"][k][split[1]].mean() for k in range(len(cr))])
                later[r] += f["future"].astype(float) / 5
            chosen = np.stack([cr[best], cr[-1]])
            earlier[r, :, :, :2] += chosen * split[0][:, None] / 3
            earlier[r, :, :, 2:] += chosen * split[2][:, None]
    return earlier, later


def run(models, sources, arms):
    rows = []
    for src in sources:
        meta, late = stats(src)
        for name in models:
            earlier, later = zip(*(load(name, src, a, len(meta[0]), len(late[0])) for a in arms), strict=True)
            for j, stage in enumerate(("selected", "16")):
                z = boot(np.concatenate([x[:, j] for x in earlier], 2), meta)
                s = {a: summarise(q) for a, q in zip(arms, np.split(z, len(arms), axis=1), strict=True)}
                for a in arms:
                    keep = ("train", "held", "gap_pp", "R_early", "R_mid")
                    record(rows, [name, src, stage, a], {k: s[a][k] for k in keep})
                    for ref in fit.ARMS:
                        if a != ref:
                            change = np.abs(s[a]["gap_pp"]) - np.abs(s[ref]["gap_pp"])
                            record(rows, [name, src, stage, a], {f"abs_gap_vs_{ref}": change})
            z = boot(np.concatenate(later, 2), late)
            d = dict(zip(arms, np.split(z, len(arms), axis=1), strict=True))
            for a in arms:
                e, m = d[a].T
                out = dict(benefit=pct(e, m))
                if a != "fixed":
                    out |= dict(early_vs_fixed=pct(d["fixed"][:, 0], e), update_vs_fixed=pct(d["fixed"][:, 1], m))
                record(rows, [name, src, "later", a], out)
            print(name, src, flush=True)
    return pd.DataFrame(rows, columns=COLUMNS)


def check(d):
    ref = pd.read_csv(NOTE / "tables/estimates.csv", dtype={"stage": str})
    rename = {("contrast", "early"): "early_vs_fixed", ("contrast", "midnight"): "update_vs_fixed"}
    ref["metric"] = [rename.get((a, m), m) if s == "later" else m for s, a, m in zip(ref.stage, ref.arm, ref.metric)]
    ref.loc[ref.metric.isin(rename.values()), "arm"] = "alternate"
    key = COLUMNS[:5]
    d = d[~d.metric.str.startswith("abs_gap")].merge(ref, on=key, suffixes=("", "_ref"), validate="1:1", how="left")
    for c in ("value", "lo", "hi"):
        np.testing.assert_allclose(d[c], d[c + "_ref"], rtol=0, atol=1e-6)
    print(len(d), "published estimates and intervals reproduced")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--sources", nargs="+", default=list(SOURCES), choices=SOURCES)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dest", type=Path)
    a = ap.parse_args()
    table = run(a.models, a.sources, fit.ARMS if a.check else (*fit.ARMS, *NEW))
    if a.check:
        check(table)
    if a.dest:
        table.to_csv(a.dest, index=False, float_format="%.9g")

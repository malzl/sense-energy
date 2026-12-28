"""Aggregate training-blind controls and assignment audit. No outcomes are exported."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom
from diagnosis import boundary, distance, contrast, matrix, solve

ROOT = Path(__file__).resolve().parents[4]
DEST = ROOT / "results/experiments/icml_comparison/recall"
ALPHA = 0.05 / 512
STEPS = [0, 1, 4, 16, 32, 64]


def scores(cr, bit):
    a = matrix(cr, bit)
    m, y, z, w = a.T
    x = contrast(cr, bit)
    n = len(bit)
    c = boundary(n, ALPHA)
    d, order, s = distance(x, c, True)
    h = int(s[(order > np.r_[order[1:], 0])].max(initial=0))
    p = min(1.0, binom.sf((n + h - 1) // 2, n, 0.5) + binom.sf((n + h) // 2, n, 0.5))
    v = solve(x, c)
    assert np.isclose(distance(v, c), 0) and np.isclose(d, abs(x - v).sum())
    successes = np.sort(x[x > 0])
    k_limit = int(binom.ppf(1 - ALPHA, n, 0.5))
    count_bound = successes[: max(0, len(successes) - k_limit)].sum() / n
    return dict(
        n=n,
        aa=m.mean(),
        ab=y.mean(),
        ba=z.mean(),
        bb=w.mean(),
        matched=(m + w).mean() / 2,
        other=(y + z).mean() / 2,
        blind=cr.mean(),
        value=x.mean(),
        k=int(sum(x > 0)),
        ties=int(sum(x == 0)),
        rate=100 * np.mean(x > 0),
        format0=100 * np.mean(m < z),
        format1=100 * np.mean(w < y),
        c=c,
        h=h,
        p=p,
        cert=d / n,
        count_bound=count_bound,
        relative=d / n / cr.mean() * 100,
        advantage=100 * x.mean() / cr.mean() / 2,
        signp=binom.sf(int(sum(x > 0)) - 1, n, 0.5),
    )


def process(complete=False):
    rows = []
    controls = []
    plots = []
    for name in sorted(DEST.glob("*_random*.npz")):
        if name.stem.endswith("_shared"):
            continue
        stem = name.stem.split("_")
        if stem[0] == "ttm":
            _, src, seed, design = stem[:4]
            size = "ttm"
        elif stem[0] == "alloc":
            _, src, size, seed, design = stem[:5]
        else:
            continue
        regime = "mixed" if name.stem.endswith("_mixed") else "fixed"
        if regime == "fixed" and seed not in ["342", "594"]:
            continue
        with np.load(name) as f:
            d = dict(f)
        t = d["train"]
        for e in STEPS:
            label = f"cr_{e}"
            if label not in d:
                continue
            for key, sel in [("fit", t), ("reserved", ~t)]:
                common = dict(
                    data=src, model=size, design=design, regime=regime, subset=key, epoch=e
                )
                b = d["bit"][sel]
                y = d[label][sel]
                x = contrast(y, b)
                s = scores(y, b)
                more = {}
                for metric in ["width", "ma", "pin", "spread"]:
                    if f"{metric}_{e}" in d:
                        more[metric] = 100 * np.mean(contrast(d[f"{metric}_{e}"][sel], b) > 0)
                rows.append(dict(**common, **s, **more))
                if (
                    key == "fit"
                    and regime == "fixed"
                    and size == "tiny"
                    and src == "sense"
                    and design == "scale"
                    and e == 16
                ):
                    # Only group counts at fixed intervals leave the private workspace
                    for r in np.arange(0.0, 8.001, 0.05):
                        plots.append(
                            dict(threshold=r, above=(x > r).sum(), below=(x < -r).sum(), c=s["c"])
                        )
                if regime == "fixed" and size == "tiny":
                    for ctrl in ["rotated", "random2"]:
                        if ctrl == "random2" and design != "scale":
                            continue
                        path = DEST / (
                            name.stem.replace("_random", "_rotated" if ctrl == "rotated" else "")
                            + ".npz"
                        )
                        if not path.exists():
                            continue
                        with np.load(path) as a:
                            if label not in a:
                                continue
                            for field in ("day", "group", "site", "train"):
                                assert np.array_equal(a[field], d[field])
                            if e == 0:
                                np.testing.assert_allclose(a[label], d[label], rtol=0, atol=1.0e-5)
                            ref = a[label][sel]
                            actual = np.abs(x - contrast(ref, b)).mean()
                            cs = scores(ref, b)
                            controls.append(
                                dict(
                                    **{**common, "regime": ctrl},
                                    **cs,
                                    actual=actual,
                                    minimum=s["cert"],
                                    fixedloss=s["blind"],
                                    own=scores(ref, a["bit"][sel])["rate"],
                                )
                            )
    records = pd.DataFrame(rows)
    controls = pd.DataFrame(controls)
    if complete:
        assert len(records) == (18 * 6 + 2 * 6 + 2 * 4) * 2
        assert len(controls) == 12 * 6 * 2
        assert len(records) + len(controls) <= 512
        assert not records.duplicated(
            ["data", "model", "design", "regime", "subset", "epoch"]
        ).any()
    records.to_csv(DEST / "scores.csv", index=False)
    controls.to_csv(DEST / "controls.csv", index=False)
    pd.DataFrame(plots).to_csv(DEST / "example.csv", index=False)
    return records, controls


if __name__ == "__main__":
    import sys

    d, r = process("--complete" in sys.argv)
    print(len(d), len(r))
    print(
        d[(d.epoch == 16) & (d.subset == "fit")][
            [
                "data",
                "model",
                "design",
                "regime",
                "n",
                "rate",
                "c",
                "h",
                "aa",
                "ab",
                "ba",
                "bb",
                "value",
                "cert",
                "advantage",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

"""Audit evaluation origin overlap and saved aggregate comparisons."""

import hashlib

import numpy as np
import pandas as pd
from panel import EXTRA, RESULT, inputs, sources


def digests(x):
    return [hashlib.sha256(np.asarray(r[-384:], dtype="<f4").tobytes()).digest() for r in x]


def check_contexts():
    a, b = set(), set()
    for path in (RESULT / "train").glob("base_*.npz"):
        with np.load(path) as f:
            a.update(digests(f["ctx"][~f["valid"]]))
            b.update(digests(f["ctx"][f["valid"]]))
    print("Distinct training and validation contexts", len(a), len(b), "common", len(a & b))
    assert not (a & b)
    for name in sources() + EXTRA:
        d = inputs(name, full=name == "sense")
        c = set(digests(d["ctx"]))
        assert not c.intersection(a | b), name
    print(
        "Zero exact matches between evaluation and head development at 384 lags or full shorter length"
    )


def check_scores():
    root = RESULT / "summary"
    df = pd.read_csv(root / "public.csv")
    assert len(df.source.unique()) == 31
    assert (df.groupby("name").size() == 31).all()
    assert (df.groupby("source").six.count() == 29).all()
    assert pd.read_csv(RESULT / "pathfm/public_official.csv")["items"].sum() == 7075
    for name in ["sense", "sense_full"]:
        d = pd.read_csv(root / (name + ".csv"), index_col=0)
        np.testing.assert_allclose(
            d.loc["base.daily_extrema", "peak"], d.loc["base.direct_native", "peak"], atol=2e-6
        )
        np.testing.assert_allclose(
            d.loc[
                ["base.implied_ar", "base.reordered", "base.asktwice_rank", "base.shuffle"], "step"
            ],
            d.loc["base.baron_rank", "step"],
            rtol=3e-6,
        )
        assert (d.capture.dropna().between(0, 100)).all()
        pair = pd.read_csv(root / (name + "_paired.csv"))
        assert pair[["gain", "lo", "hi"]].notna().all().all()
        assert pair.wins.between(0, 77).all()
        for row in pair.itertuples():
            u, v = d.loc[row.method, row.metric], d.loc[row.ref, row.metric]
            expected = u - v if row.metric == "capture" else 100 * (1 - u / v)
            np.testing.assert_allclose(expected, row.gain, atol=1e-8)
    print("Case counts, score coverage, marginal controls and paired estimates verified")


if __name__ == "__main__":
    check_contexts()
    check_scores()

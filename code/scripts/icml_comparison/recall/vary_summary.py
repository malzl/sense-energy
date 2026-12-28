"""Reproduce the short-exposure summaries from aggregate scores alone."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from diagnosis import boundary
from scipy.stats import binom


def summary(path):
    t = pd.read_csv(path)
    groups = ["subset", "data", "regime", "epoch"]
    assert t.groupby(groups).size().eq(3).all()
    assert not t.duplicated([*groups, "seed"]).any()
    assert len(t) == 24 * t.data.nunique()
    assert (t.correct + t.ties <= t.n).all()
    assert np.allclose(t.recovered, 100 * t.correct / t.n)
    assert np.allclose(t.advantage, 50 * t["mean"] / t.independent)
    assert np.allclose(t.relative, 100 * t.cert / t.independent)
    assert np.array_equal(t.threshold, [boundary(row.n, row.alpha) for row in t.itertuples()])
    h = t.maximum
    p = binom.sf((t.n + h - 1) // 2, t.n, 0.5) + binom.sf((t.n + h) // 2, t.n, 0.5)
    assert np.allclose(t.p, np.minimum(p, 1.0), atol=1.0e-15)
    t["detected"] = t.maximum > t.threshold
    assert (t.detected == (t.cert > 0)).all()
    assert (t.detected == (t.p <= t.alpha)).all()
    print(
        t.groupby(groups)
        .agg(
            {
                "detected": "sum",
                "recovered": ["min", "mean", "max"],
                "advantage": ["min", "mean", "max"],
                "cert": "max",
            }
        )
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "table",
        type=Path,
        nargs="?",
        default=Path("results/experiments/icml_comparison/recall/vary.csv"),
    )
    summary(parser.parse_args().table)

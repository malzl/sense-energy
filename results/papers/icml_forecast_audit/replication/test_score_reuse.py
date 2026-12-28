"""Recalculate the two descriptive summaries and verify the link to Figure 4."""

import numpy as np
import pandas as pd
from score_reuse import MODELS, TABLES, measures, verify


def test_reductions_and_gaps():
    d = measures(pd.read_csv(TABLES / "score_reuse.csv"))
    assert len(d) == 46
    verify(d)
    train = d[["train1", "train2"]].mean(axis=1)
    held = d[["held1", "held2"]].mean(axis=1)
    np.testing.assert_allclose(d.reduction, 100 * (held - train) / held)
    for src, corr in [("sense", 0.94), ("uci", 0.89)]:
        sub = d[d.data == src]
        assert len(sub) == 23
        assert np.isclose(np.corrcoef(sub.reduction, sub.gap)[0, 1], corr, atol=0.005)
        for model in MODELS:
            epoch = sub.loc[sub.comparison == model, "passes_or_updates"]
            assert sorted(epoch) == ([1000] if model == "lora" else [1, 2, 4, 8, 16])
    assert np.isclose(np.corrcoef(d.reduction, d.gap)[0, 1], 0.91, atol=0.005)


def test_two_schedule_points_per_dataset():
    d = measures(pd.read_csv(TABLES / "score_reuse.csv"))
    for source, expected in [("sense", [2.684, 1.804]), ("uci", [5.100, 3.900])]:
        group = d[d.data == source].set_index("comparison")
        for model, gap in zip(["autogluon", "early_stopping"], expected, strict=True):
            row = group.loc[model]
            assert np.isclose(row.gap, gap, atol=0.00055)
            assert (
                np.isnan(row.passes_or_updates)
                if model == "early_stopping"
                else row.passes_or_updates == 1000
            )
            assert row.train1 > row.train2 and row.held1 > row.held2

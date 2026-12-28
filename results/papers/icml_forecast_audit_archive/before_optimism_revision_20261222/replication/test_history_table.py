"""Check aggregates covering random history lengths on the two electricity datasets."""

import numpy as np
import pandas as pd

from history_table import HERE, make


def test_history_scores():
    for src, ns in [("sense", (21966, 19950)), ("uci", (27120, 27760))]:
        root = HERE / src
        s = pd.read_csv(root / "sampling.csv").iloc[0]
        assert s.source == src and s.trainable == 1206912
        assert s.draws == 32000 and s.steps == 1000
        assert 0 < s.repeated_origins <= s.draws - s.unique_origins
        assert s.observed_labels <= (s.draws - s.missing_all) * 63
        assert s.min_context <= 336 and s.full_context < s.draws
        x = pd.read_csv(root / "estimates.csv").set_index(["short", "period"])
        for k in (96, 336):
            d = x.loc[k]
            assert (d.loc["training", "n"], d.loc["later", "n"]) == ns
            assert d.loc["sampled", "n"] == d.loc["matched", "n"]
            assert d.loc["exact", "n"] <= s.exact_1630
            assert d.loc["sampled", "n"] <= s.full_context
            for stage in ("before", "after"):
                gain = 100 * (1 - d[stage + "_long"] / d[stage + "_short"])
                np.testing.assert_allclose(d[stage + "_gain"], gain)
        np.testing.assert_allclose(x.change, x.after_gain - x.before_gain)
        g = pd.read_csv(root / "gaps.csv")
        assert len(g) == 6 and (g.change_lo < g.change_hi).all()
        for row in g.itertuples():
            pair = x.loc[row.short]
            for stage in ("before", "after"):
                gains = pair[stage + "_gain"]
                assert np.isclose(gains[row.comparison] - gains[row.base], getattr(row, stage + "_gap"))
        np.testing.assert_allclose(g.change, g.after_gap - g.before_gap)
    assert make().count("336 to 2,048") == 4

"""Cross-check the displayed issue time comparisons without training any models."""

import re

import numpy as np
import pandas as pd
from summary_table import HERE, make, rows


def test_two_time_refits():
    varied = pd.read_csv(HERE / "tables/vary_fold.csv").query("epoch == 16 and share == 70")
    result = list(rows())
    for i, regime in enumerate(("undiluted", "variable_alone", "fixed", "variable")):
        scores = varied[varied.regime == regime].sort_values("data")
        _, _, gains = result[i]
        for field, column in (("reused", "training"), ("withheld", "held_out")):
            expected = 100 * (1 - scores[field + "_midnight"] / scores[field + "_early"])
            np.testing.assert_allclose(gains[column], expected)
        np.testing.assert_allclose(gains.crps, (scores.withheld_early + scores.withheld_midnight)/2)


def test_four_time_refits(monkeypatch):
    # Compare directly pooled scores to the independent reconstruction that
    # weights assignments before pooling the three experiments.
    monkeypatch.syspath_prepend(str(HERE / "issue_times"))
    from reproduce import TABLES, compare

    reference = compare(pd.read_csv(TABLES / "balanced.csv"), pd.read_csv(TABLES / "early.csv"))
    refits = reference["early_comparisons"].query("fit == 'refitted' and epoch == 16")
    for (_, _, gains), mode in zip(list(rows())[4:6], ("issue_lead", "target_clock"), strict=True):
        expected = refits[refits["mode"] == mode].sort_values("source")
        np.testing.assert_allclose(gains.training, expected.used)
        np.testing.assert_allclose(gains.held_out, expected.withheld)
        # Reconstruct the average from means by assignment and fold, independently.
        raw = pd.read_csv(TABLES / "early.csv")
        sel = raw[(raw["mode"] == mode) & ~raw.used & (raw.epoch == 16)
                  & raw.evaluated.isin(["16:30", "00:00"])]
        for source, part in sel.groupby("source"):
            np.testing.assert_allclose(gains.loc[source, "crps"], np.average(part.crps, weights=part.n))


def test_rounding_and_column_order():
    block = make()
    assert block.index("{SENSE}") < block.index("{Portugal}")
    values = [re.findall(r"\$(-?\d+\.\d)\$", line) for line in block.splitlines()]
    values = [v for v in values if v]
    assert len(values) == 6 and all(len(v) == 6 for v in values)
    mean_scores = re.findall(r"\$(-?\d+\.\d\d)\$", block)
    assert mean_scores == ["10.11","7.88","10.05","7.99","9.33","7.38","9.44","7.54",
                           "10.25","8.19","10.11","7.98"]
    assert values[0] == ["-4.0", "5.3", "9.4", "-7.3", "5.2", "12.5"]
    assert values[1] == ["2.8", "4.9", "2.1", "2.1", "6.0", "3.9"]


def test_low_rank_fits():
    lora = pd.read_csv(HERE / "tables/lora.csv").sort_values("data")
    assert lora.data.tolist() == ["sense", "uci"]
    assert (lora.steps == 1000).all() and (lora.rate == 5).all()
    assert (lora.trainable == 1206912).all()
    assert (lora.n_presented == lora.steps * 32 * 5).all()
    assert lora.n_eligible.tolist() == [993 * 2 * 4, 1200 * 2 * 4]
    assert (lora.n_eligible == lora.n_unique).all()
    assert (lora.actual_early - 0.7).abs().max() < 0.01
    np.testing.assert_allclose(lora.withheld, 100 * (1 - lora.midnight / lora.early))
    np.testing.assert_allclose(lora.withheld - lora.reused, lora.distortion)
    assert lora.distortion.round(1).tolist() == [0.5, 0.8]
    assert (lora.reused > 0).all() and (lora.withheld > 0).all()

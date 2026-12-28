"""Independent checks for the aggregate comparisons in Figure 4."""

from itertools import product

import numpy as np
import pandas as pd
from gap_comparison import KEYS, TABLES, calculate, load, rankings


def test_all_eligible_comparisons():
    d = load()
    expected = []
    for group, shares in [
        ("bolt_time", (10, 30, 50, 70, 90)),
        ("bolt_history", (50, 70)),
        ("c2_rate6", (70,)),
        ("c2_rate5", (70,)),
    ]:
        expected.extend(product(("sense", "uci"), [group], (1, 2, 4, 8, 16), shares))
    pd.testing.assert_frame_equal(
        d, pd.read_csv(TABLES / "gap_comparison.csv"), atol=1e-10, rtol=1e-10
    )
    assert len(d) == 90
    assert set(d[KEYS].itertuples(index=False, name=None)) == set(expected)
    assert (d.loc[d.share == 50, "prediction"] == 0).all()
    # Only the four means from the equal-share fit enter the prediction.
    columns = ["share", "m11", "m12", "m21", "m22"]
    np.testing.assert_allclose(calculate(d[columns]), d.prediction, atol=1e-10)
    s = d.share / 100
    e = (d.m11 + d.m21) / 2
    exact = 100 * (s - 0.5) * (d.m12 * d.m21 - d.m11 * d.m22) / (e * (s * d.m11 + (1 - s) * d.m21))
    np.testing.assert_allclose(exact, d.prediction, atol=1e-10)


def test_errors_and_directions():
    d = load()
    for part, size, error, zero, sign, closer in (
        (d, 90, 1.18, 3.69, None, None),
        (d[d.share != 50], 70, 1.21, 4.43, 66, 61),
        (d[d.share == 70], 40, 0.77, 3.39, 37, 36),
        (d[d.share == 50], 20, 1.10, 1.10, None, None),
    ):
        actual = part.withheld - part.reused
        absolute = (part.prediction - actual).abs()
        assert len(part) == size
        assert np.isclose(absolute.mean(), error, atol=0.005)
        assert np.isclose(actual.abs().mean(), zero, atol=0.005)
        if sign is not None:
            right = part.prediction * actual > 0
            assert right.sum() == sign
            assert part.loc[~right, "epoch"].max() == 2
            assert (absolute < actual.abs()).sum() == closer


def test_preferred_setting():
    d = rankings(load().query("share != 50"))
    assert ((d.share - 50) * d.measured > 0).sum() == 67
    # Check the rankings from unrounded percentage benefits independently.
    v50 = 100 * (1 - (d.m12 + d.m22) / (d.m11 + d.m21))
    np.testing.assert_array_equal((v50 - d.prediction) * v50 < 0, d.predicted_reversal)
    np.testing.assert_array_equal(np.sign(d.reused) != np.sign(d.withheld), d.observed_reversal)
    use_time = d.comparison != "bolt_history"
    early = d[use_time & (d.share > 50)]
    assert len(early) == 40
    counts = pd.crosstab(early.predicted_reversal, early.observed_reversal)
    np.testing.assert_array_equal(counts.to_numpy(), [[26, 1], [2, 11]])
    extra = early[early.predicted_reversal & ~early.observed_reversal]
    assert (extra.share == 90).all() and (extra.epoch == 16).all()
    missed = early[~early.predicted_reversal & early.observed_reversal].iloc[0]
    assert (missed.data, missed.epoch, missed.share) == ("uci", 4, 70)
    for other, n in [(d[use_time & (d.share < 50)], 20), (d[~use_time], 10)]:
        assert len(other) == n
        assert not other.predicted_reversal.any() and not other.observed_reversal.any()


def test_same_configuration_at_two_rates():
    d = load()
    s = d[(d.data == "sense") & (d.share == 70) & d.epoch.isin([1, 4, 16])]
    for group, predicted, measured in [
        ("c2_rate6", [0.1, 0.6, 1.7], [0.2, 0.7, 1.4]),
        ("c2_rate5", [0.9, 2.5, 8.6], [0.9, 2.8, 9.4]),
    ]:
        rows = s[s.comparison == group].sort_values("epoch")
        np.testing.assert_allclose(rows.prediction, predicted, atol=0.05)
        np.testing.assert_allclose(rows.measured, measured, atol=0.05)


def test_original_scores():
    d = load()
    modern = pd.read_csv(TABLES / "modern.csv").query("epoch > 0")
    modern["comparison"] = np.where(
        modern.model == "bolt", "bolt_time", "c2_rate" + modern.rate.astype(str)
    )
    verified = d.merge(modern, on=KEYS, suffixes=["", "_other"], validate="one_to_one")
    assert len(verified) == 50
    np.testing.assert_allclose(verified.prediction, verified.predicted_distortion, atol=1e-8)
    np.testing.assert_allclose(verified.reused, verified.reused_other, atol=1e-8)
    np.testing.assert_allclose(
        verified.withheld, 100 * (1 - verified.midnight / verified.early), atol=1e-8
    )
    history = pd.read_csv(TABLES / "study_history.csv").query("share == 70")
    result = d[d.comparison == "bolt_history"].merge(history, on=["data", "epoch", "share"])
    assert len(result) == 10
    np.testing.assert_allclose(result.prediction, result.recorded, atol=1e-8)


def test_final_epoch_and_direction_of_errors():
    all_shares = load().query("share != 50")
    assert all_shares.groupby(["data", "comparison", "share"]).size().to_list() == [5] * 14
    last = all_shares.query("epoch == 16")
    times = last.query("comparison == 'bolt_time'")
    for group, n, absolute, zero in [(last, 14, 2.2, 10.0), (times, 8, 3.0, 12.5)]:
        assert len(group) == n
        gap = group.withheld - group.reused
        assert np.isclose(abs(group.prediction - gap).mean(), absolute, atol=0.05)
        assert np.isclose(abs(gap).mean(), zero, atol=0.05)
    assert (times.prediction.abs() > times.measured.abs()).sum() == 6

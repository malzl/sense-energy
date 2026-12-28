"""Recalculate the application results from aggregate CSV files alone."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
DATASETS = ["sense", "uci"]


def test_later_dates():
    rows = pd.read_csv(TABLES / "application.csv").query("design == 'issue' and regime == 'fixed'")
    before = rows.query("epoch == 0").set_index("data").loc[DATASETS]
    after = rows.query("epoch == 16").set_index("data").loc[DATASETS]
    assert after.cases.tolist() == before.cases.tolist() == [19950, 27760]
    # Pool the two issue times before comparing the fitted and initial models.
    relative = (after.laterA + after.laterB) / (before.laterA + before.laterB)
    assert (100 * (1 - relative)).round(1).tolist() == [22.3, 6.3]
    assert (100 * (1 - after.laterB / after.laterA)).round(1).tolist() == [11.6, 7.0]
    assert (after.loc["sense", "wins"], after.loc["sense", "sites"]) == (74, 77)


def test_early_share():
    mix = pd.read_csv(TABLES / "mix.csv").query("share == 70 and epoch == 4")
    four = mix.set_index("data").loc[DATASETS]
    # The issue time columns in mix.csv belong to the equal-share fit.
    # modern.csv also gives both scores on dates held out for these refits.
    scores = pd.read_csv(TABLES / "modern.csv").query(
        "model == 'bolt' and share == 70 and epoch == 4"
    )
    refits = scores.set_index("data").loc[DATASETS]
    held_out = 100 * (1 - refits.midnight / refits.early)
    np.testing.assert_allclose(held_out, four.withheld)
    assert four.reused.round(1).tolist() == [2.4, -0.2]
    assert held_out.round(1).tolist() == [5.6, 5.3]
    np.testing.assert_allclose(held_out - four.reused, four.distortion)
    counts = pd.read_csv(TABLES / "site_counts.csv").query("share == 70")
    sixteen = counts.set_index("data").loc[DATASETS]
    assert sixteen.understates.tolist() == [65, 68]
    assert sixteen.series.tolist() == [77, 80]


def test_all_repetitions():
    r = pd.read_csv(TABLES / "study_repeat.csv").query("epoch == 16")
    assert r.groupby("data").size().to_dict() == {"sense": 4, "uci": 4}
    assert (r.reused < 0).all() and (r.withheld > 0).all()
    np.testing.assert_array_equal(np.round([-r.reused.max(), -r.reused.min(),
                                           r.withheld.min(), r.withheld.max()]), [1, 7, 2, 6])
    values = r.groupby("data")[["reused", "withheld", "distortion"]].mean().loc[DATASETS]
    np.testing.assert_array_equal(values.round(1), [[-3.1, 4.9, 8.0], [-6.0, 3.2, 9.2]])
    np.testing.assert_allclose(r.withheld - r.reused, r.distortion)


def test_epochs_and_single_splits():
    r = pd.read_csv(TABLES / "modern.csv").query("model == 'bolt' and share == 70 and epoch > 0")
    m = r.assign(crps=(r.early + r.midnight) / 2).pivot(index="data", columns="epoch", values="crps")
    assert m.columns.tolist() == [1, 2, 4, 8, 16]
    assert m.loc[DATASETS].idxmin(axis=1).tolist() == [2, 4]
    np.testing.assert_array_equal(m.loc[DATASETS].round(2),
                                  [[10.22, 9.96, 9.99, 9.98, 10.21],
                                   [8.04, 7.87, 7.86, 7.88, 7.90]])
    np.testing.assert_array_equal(r.query("epoch == 4").set_index("data").loc[DATASETS].distortion.round(1),
                                  [3.2, 5.5])
    s = pd.read_csv(TABLES / "refits.csv").query("fold > 0")
    limits = (s.unseen - s.reused).groupby(s.data).agg(["min", "max"])
    np.testing.assert_array_equal(limits.loc[DATASETS].round(1), [[17.3, 19.7], [20.8, 28.6]])


def test_time_step_before_fine_tuning():
    rows = pd.read_csv(TABLES / "application.csv").query(
        "design == 'scale' and regime == 'fixed' and epoch == 0"
    ).set_index("data").loc[DATASETS]
    np.testing.assert_array_equal((100 * (1 - rows.laterB/rows.laterA)).round(1), [26.8, 29.8])

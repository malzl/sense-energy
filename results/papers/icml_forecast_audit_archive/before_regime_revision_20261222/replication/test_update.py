"""Cross-check each new comparison from public aggregate losses."""

import numpy as np
import pandas as pd
from update import T


def test_schedules_and_selection():
    df = pd.read_csv(T / "origins.csv")
    assert len(df) == 6 and not df.duplicated(["data", "arm"]).any()
    for col in ["train", "held", "later"]:
        np.testing.assert_allclose(df[col + "_gain"], 100 * (1 - df[col + "_b"] / df[col + "_a"]))
        assert (df[col + "_lo"] < df[col + "_hi"]).all()
    np.testing.assert_allclose(df.held_gain - df.train_gain, df.gap)
    for r in df.itertuples():
        steps = np.array([int(v) for v in r.steps.split("-")])
        assert len(steps) == 5 and ((steps >= 0) & (steps <= 1000) & (steps % 100 == 0)).all()
        assert 32 * steps.sum() == r.total
        if r.arm == "native":
            assert r.n_at_336 / r.total < 0.003 and abs(r.gap) < 0.2 and r.lo < 0 < r.hi
        else:
            assert r.train_gain < 0 < r.held_gain and r.later_lo > 0 and r.n_at_336 == r.total
    d = df.pivot(index="data", columns="arm", values="gap")
    c = pd.read_csv(T / "origin_contrast.csv").set_index("data").loc[d.index]
    np.testing.assert_allclose(d.incumbent - d.native, c.change)
    assert (c.train_max < 0).all() and (c.later_min > 0).all() and (c.change_min > 0).all()
    np.testing.assert_allclose(c.change, [5.82, 4.935], atol=0.001)


def test_neither_forecast_assigned():
    # Reconstruct the entire table from the separately recorded 2026 fold means.
    scores = pd.read_csv(T.parent / "issue_times/tables/balanced.csv")
    tab = pd.read_csv(T / "intermediate.csv")
    assert len(tab) == 12 and tab.max_difference.max() < 1.0e-10
    for row in tab.itertuples():
        origins = {1: ["17:00"], 2: ["20:00"], 12: ["17:00", "20:00"]}[row.assigned]
        d = scores[
            (scores.source == row.data)
            & (scores["mode"] == row.mode)
            & (scores.epoch == 16)
            & scores.assigned.isin(origins)
        ]
        for used, col in [(True, "train"), (False, "held")]:

            def mean(key):
                z = d[(d.evaluated == key) & (d.used == used)]
                assert z.n.sum() == row.per_seed * 3 * (3 if used else 1)
                return np.average(z.crps, weights=z.n)

            a, b = mean("16:30"), mean("00:00")
            np.testing.assert_allclose(
                [a - b, 100 * (1 - b / a)],
                [getattr(row, col), getattr(row, col + "_pct")],
                atol=1.0e-10,
            )
    np.testing.assert_allclose(tab.held - tab.train, tab["diff"])
    np.testing.assert_allclose(tab.held_pct - tab.train_pct, tab.gap)
    both = tab[(tab.assigned == 12) & (tab["mode"] == "issue_lead")].sort_values("data")
    np.testing.assert_allclose(both["diff"], [1.191295, 0.852176], atol=1.0e-6)
    assert (both.diff_lo > 0).all()


def test_later_scores():
    x = pd.read_csv(T / "later_scores.csv")
    assert len(x) == 16 and x.max_prior_change.max() < 1.0e-10
    for k in ["train", "held", "later"]:
        np.testing.assert_allclose(x[k + "_gain"], 100 * (1 - x[k + "_late"] / x[k + "_early"]))
    original = pd.read_csv(T / "study_repeat.csv").query("epoch==16")
    for row in original.itertuples():
        arm = "intensive" if row.rep == 0 else f"repeat{int(row.rep)}"
        v = x[(x.data == row.data) & (x.arm == arm)].iloc[0]
        np.testing.assert_allclose([v.train_gain, v.held_gain], [row.reused, row.withheld])
        assert v.later_lo > 0 and v.later_days == {"sense": 19950, "uci": 27760}[row.data]
    for src in ("sense", "uci"):
        for arm, key in [("default", "default"), ("selected", "stop")]:
            a = pd.read_csv(T / f"bolt_{src}_{key}_scores.csv").query("setting==@arm").iloc[0]
            b = x[(x.data == src) & (x.arm == arm)].iloc[0]
            np.testing.assert_allclose([a.reused, a.withheld], [b.train_gain, b.held_gain])


def test_model_comparisons():
    a = pd.read_csv(T / "matched_models.csv")
    assert len(a) == 55 and (a.groupby(["data", "code"]).size() == 5).all()
    for key in ["train", "held", "later"]:
        np.testing.assert_allclose(
            a[key], 100 * (1 - a[key + "_b"] / a[key + "_a"]), equal_nan=True
        )
    np.testing.assert_allclose(a.gap, a.held - a.train)
    assert (a.later.notna() == ((a.epoch == 16) & (a.data != "noaa"))).all()
    b = a[a.epoch == 16]
    assert (b[b.share > 0.5].lo > 0).all() and (b[b.share < 0.5].hi < 0).all()
    for _, z in b.groupby("data"):
        assert z.pairs.nunique() == 1
        if len(z) > 1:
            k = z.set_index("code")
            assert abs(k.loc["scale70", "share"] + k.loc["scale30", "share"] - 1) < 1.0e-10


def test_constant_update():
    x = pd.read_csv(T / "matched_budget.csv")
    assert (x.balanced > 0).all()
    for col in ("projection_excess", "linear_excess"):
        np.testing.assert_allclose((-x.other_withheld).clip(lower=0), x[col])
    y = pd.read_csv(T / "paired_errors.csv")
    assert y.groupby(["data", "comparison"]).ngroups == 8
    cols = ["zero_error", "linear_error", "full_error"]
    np.testing.assert_allclose(
        y.groupby(["data", "comparison"])[cols].mean().mean(), [3.56, 0.924, 0.884], atol=0.001
    )

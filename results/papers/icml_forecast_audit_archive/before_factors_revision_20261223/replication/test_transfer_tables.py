"""Tests on the aggregate replication tables for the half-hourly experiments."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
T = ROOT / "tables"
ARMS = (
    "incumbent",
    "midnight",
    "uniform",
    "native",
    "early",
    "aligned_early",
    "aligned_incumbent",
    "all_leads",
)
LONG = ("incumbent", "midnight", "early", "aligned_early", "aligned_incumbent")


def datasets():
    return (
        pd.read_csv(T / f"transfer_{s}.csv") for s in ("choices", "metrics", "curves")
    )


def test_assignment_sizes():
    f, _, _ = datasets()
    assert len(f) == 2 * 8 * 4 * 5
    assert (
        f.n_train + f.n_test + f.n_validation == f.src.map({"sense": 1986, "uci": 2400})
    ).all()
    assert (
        f.steps.isin(np.arange(0, 1001, 100)).all()
        and (f.validation <= f.initial + 1.0e-6).all()
    )
    assert (f.examples == f.steps * 32).all()
    for (src, r), part in f.groupby(["src", "repeat"]):
        assert set(part.arm) == set(ARMS)
        assert set(part.fold) == set(range(5))
        assert not part.duplicated(["arm", "fold"]).any()
        assert (
            (part.groupby("fold")[["n_train", "n_validation", "n_test"]].nunique() == 1)
            .all()
            .all()
        )
    for a, z in f.groupby("arm"):
        if a in ("incumbent", "all_leads", "aligned_incumbent"):
            assert (z.at_1630 == z.examples).all()
        if a == "midnight":
            assert (z.at_midnight == z.examples).all()
        if a == "uniform":
            assert 0.05 < z.at_midnight.sum() / z.examples.sum() < 0.07


def test_gain_identity():
    _, m, c = datasets()
    assert not c.duplicated(["arm", "src", "metric", "extra"]).any()
    assert (c.sim_lo <= c["mean"]).all() and (c.sim_hi >= c["mean"]).all()
    assert (c.lo <= c.hi).all()
    for (src, a), rows in c.groupby(["src", "arm"]):
        z = rows.pivot(index="extra", columns="metric", values="mean")
        assert list(z.index) == (list(range(-1, 16)) if a in LONG else [0, 15])
        np.testing.assert_allclose(z.gain, z.held_loss - z.train_loss, atol=2e-8)
        np.testing.assert_allclose(z.gap, z.held_value - z.train_value, atol=2e-8)
        adjusted = (
            100
            * (z.gain.loc[0] * z.held_loss / z.held_loss.loc[0] - z.gain)
            / z.train_loss.loc[0]
        )
        np.testing.assert_allclose(z.gap, adjusted, atol=2e-8)
        for stage in ("train", "held", "later"):
            val = z[stage + "_value"]
            loss = z[stage + "_loss"]
            np.testing.assert_allclose(val, 100 * (1 - loss / loss.loc[0]), atol=2.0e-8)
            row = m.query("src==@src and arm==@a and metric==@stage").iloc[0]
            np.testing.assert_allclose(row["mean"], val.loc[15])
    assert (m.minimum <= m.maximum).all()
    np.testing.assert_allclose(
        m.minimum, m[["run1", "run2", "run3", "run4"]].min(axis=1)
    )
    np.testing.assert_allclose(
        m.maximum, m[["run1", "run2", "run3", "run4"]].max(axis=1)
    )


def test_retraining_and_held_forecasts():
    _, m, _ = datasets()
    for col in ("mean", "run1", "run2", "run3", "run4"):
        for src, part in m.groupby("src"):
            v = part.pivot(index="arm", columns="metric", values=col)
            fixed = v.loc["incumbent"]
            assert set(v.index) == set(ARMS)
            np.testing.assert_allclose(
                v.new_policy, 100 * (1 - v.midnight_loss / fixed.early_loss), atol=2e-8
            )
            np.testing.assert_allclose(
                v.new_policy, fixed.later + v.retraining_pp, atol=2e-8
            )
            np.testing.assert_allclose(
                v.early_cost, 100 * (v.early_loss / fixed.early_loss - 1), atol=2e-8
            )
            np.testing.assert_allclose(
                v.extra_retraining,
                100 * (1 - v.midnight_loss / fixed.midnight_loss),
                atol=2e-8,
            )
            np.testing.assert_allclose(v.gap, v.held - v.train, atol=2e-8)
            for a, k in [("early", 16), ("incumbent", 15)]:
                new = v.loc["aligned_" + a]
                original = v.loc[a]
                np.testing.assert_allclose(
                    new.difference_in_attenuation,
                    original[f"drop_{k}"] - new[f"drop_{k}"],
                    atol=2e-8,
                )
                np.testing.assert_allclose(
                    new.difference_in_attenuation,
                    new.change_at_midnight - new.change_at_assigned,
                    atol=2e-8,
                )
            for a in ("early", "aligned_early", "midnight"):
                t = v.loc[a]
                np.testing.assert_allclose(t.rebound, t.gain_16 - t.gain_15, atol=2e-8)
                np.testing.assert_allclose(
                    t.change_in_slope, t.gain_16 - 2 * t.gain_15 + t.gain_14, atol=2e-8
                )


def test_omissions_and_improvements():
    g = pd.read_csv(T / "transfer_groups.csv")
    assert len(g) == 2 * len(ARMS) * 7 * 2
    assert not g.duplicated(["src", "arm", "comparison", "metric"]).any()
    assert (
        (g.positive >= 0) & (g.negative >= 0) & (g.positive + g.negative <= g.n)
    ).all()
    for (s, k), p in g.groupby(["src", "comparison"]):
        assert set(p.arm) == set(ARMS)
        assert set(p.metric) == {
            "train",
            "held",
            "later",
            "gap",
            "new_policy",
            "early_cost",
            "retraining_pp",
        }
        if k == "omit_group":
            assert (p.n == (18 if s == "sense" else 80)).all()
            assert (p.minimum <= p["mean"]).all() and (p["mean"] <= p.maximum).all()
        else:
            assert k == "individual_series"
            assert (p.n == (77 if s == "sense" else 80)).all()
            assert p[["minimum", "maximum"]].isna().all().all()
        m = p.pivot(index="arm", columns="metric", values="mean")
        np.testing.assert_allclose(m.gap, m.held - m.train, atol=2e-8)
        np.testing.assert_allclose(
            m.new_policy, m.loc["incumbent", "later"] + m.retraining_pp, atol=2e-8
        )


def test_choices_for_each_series():
    df = pd.read_csv(T / "transfer_decisions.csv")
    assert len(df) == 8 and not df.duplicated(["src", "rule"]).any()
    assert (df.improved + df.missed == df.later_midnight).all()
    assert (df.improved + df.worsened == df.chose_midnight).all()
    assert (df.improved + df.worsened + df.missed + df.kept_correctly == df.n).all()
    assert (df.lo <= df.hi).all()
    g = (
        pd.read_csv(T / "transfer_groups.csv")
        .query("comparison=='individual_series' and arm=='incumbent'")
        .set_index(["src", "metric"])
    )
    m = (
        pd.read_csv(T / "transfer_metrics.csv")
        .query("arm=='incumbent'")
        .set_index(["src", "metric"])
    )
    for src, d in df.groupby("src"):
        d = d.set_index("rule")
        assert d.loc["train", "chose_midnight"] == g.loc[(src, "train")].positive
        assert d.loc["test", "chose_midnight"] == g.loc[(src, "held")].positive
        assert d.loc["all", "chose_midnight"] == d.loc["all", "n"]
        assert d.loc["none", "chose_midnight"] == 0
        assert (d.later_midnight == g.loc[(src, "later")].positive).all()
        np.testing.assert_allclose(
            d.reduction,
            100 * (1 - d.later_score / d.loc["none", "later_score"]),
            atol=2e-8,
        )
        np.testing.assert_allclose(
            d.loc["all", ["reduction", "lo", "hi"]].to_numpy(dtype=float),
            m.loc[(src, "later"), ["mean", "lo", "hi"]].to_numpy(dtype=float),
            atol=2e-8,
        )

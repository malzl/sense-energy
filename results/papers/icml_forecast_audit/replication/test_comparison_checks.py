"""Independent checks for the matched comparisons and uncertainty analysis."""

from pathlib import Path
import numpy as np
import pandas as pd
import comparison_checks as c
from interval_table import intervals

HERE = Path(__file__).parent
T = HERE / "tables"


def test_repetition_weights_act_on_whole_fits():
    # The second set of draws always uses repetition three. The first is uniform.
    # A change in the weights of records must preserve both proportional columns.
    x = np.arange(1.0, 4 * 10 + 1).reshape(4, 10, 1)
    x = np.concatenate((x, 3 * x, x + 1), axis=2)
    counts = np.tile([0, 0, 4, 0], (c.N, 1))
    g = np.arange(10) % 4
    dates = np.arange(10) * 7
    z = c.repeat_draws(x, g, dates, counts)
    np.testing.assert_allclose(z[0], x.mean((0, 1)))
    np.testing.assert_allclose(z[1 : c.N + 1], c.est.weighted(g, dates, x.mean(0)))
    np.testing.assert_allclose(z[c.N + 1 :], c.est.weighted(g, dates, x[2]))
    np.testing.assert_allclose(z[:, 0] * 3, z[:, 1])
    np.testing.assert_allclose(z[:, 0] + 1, z[:, 2])


def test_common_selection_and_no_initialisation():
    v = np.full((2, 4, 6), 10.0)
    v[:, :, 0] = 0
    v[0, 1, 1] = 1
    v[1, 3, 3] = 2
    v[:, 2, 5] = 3
    assert c.shared_selection(v) == (2, 5)
    assert c.shared_selection(v[::-1]) == (2, 5)


def test_conditional_reproduction():
    r = pd.read_csv(T / "repetitions.csv").set_index(
        ["src", "metric"], verify_integrity=True
    )
    m = pd.read_csv(T / "transfer_metrics.csv").set_index(
        ["src", "arm", "metric"], verify_integrity=True
    )
    assert len(r) == 36 and (r.joint_lo <= r.joint_hi).all()
    assert r.joint_fraction.between(0, 1).all()
    for src in ("sense", "uci"):
        for new, arm, old in (
            ("train", "incumbent", "train"),
            ("held", "incumbent", "held"),
            ("gap", "incumbent", "gap"),
            ("update", "incumbent", "later"),
            ("gain_difference", "incumbent", "drop_15"),
            ("uniform_gap", "uniform", "gap"),
            ("narrowing", "uniform", "gap_reduction"),
            ("sampled", "native", "new_policy"),
            ("extra_points", "midnight", "retraining_pp"),
            ("dedicated", "midnight", "new_policy"),
            ("uniform", "uniform", "new_policy"),
            ("uniform_early_cost", "uniform", "early_cost"),
            ("dedicated_vs_uniform", "midnight", "midnight_vs_uniform"),
        ):
            a = r.loc[src, new]
            b = m.loc[src, arm, old]
            np.testing.assert_allclose(
                [a.estimate, a.conditional_lo, a.conditional_hi],
                [b["mean"], b.lo, b.hi],
                atol=5e-8,
            )
        f = r.loc[src]
        np.testing.assert_allclose(
            f.loc["update", "estimate"] + f.loc["extra_points", "estimate"],
            f.loc["dedicated", "estimate"],
        )
        assert f.loc["gap", "joint_lo"] > 0 and f.loc["extra_points", "joint_lo"] > 0
        assert (
            f.loc["uniform_early_cost", "joint_lo"]
            < 0
            < f.loc["uniform_early_cost", "joint_hi"]
        )
        assert np.isclose(
            f.loc["reversal", "joint_fraction"] * c.N,
            round(f.loc["reversal", "joint_fraction"] * c.N),
        )
    assert intervals() in (HERE.parent / "supplements.tex").read_text()


def test_exposure_cells():
    x = pd.read_csv(T / "exposure.csv")
    keys = ["src", "model", "decay"]
    assert len(x) == 56 and not x.duplicated(keys + ["first"]).any()
    assert (x.groupby(keys).size() == 2).all()
    for i in range(5):
        assert x[f"epochs_{i}"].isin([1, 2, 4, 8, 16]).all()
        assert x[f"rate_{i}"].isin([1e-3, 1e-4, 1e-5, 1e-6]).all()
    np.testing.assert_allclose(x.gap_first - x.gap_second, x.narrowing, atol=1e-7)
    np.testing.assert_allclose(
        x.gap_first.abs() - x.gap_second.abs(), x.absolute_narrowing, atol=1e-7
    )
    np.testing.assert_allclose(x.gain_second - x.gain_first, x.gain_change, atol=1e-7)
    a = x.query("first=='early'")
    b = a[a.model.str.startswith("bolt")]
    assert len(b) == 8 and b.gain_change.abs().max() < 0.05
    assert len(a) == 28 and (a.absolute_narrowing > 0).all()
    assert list(b[["gap_first", "gap_second"]].abs().median().round(1)) == [6.3, 0.5]
    assert list(
        a[~a.model.isin(["linear", "patch"])][["gap_first", "gap_second"]]
        .abs()
        .median()
        .round(1)
    ) == [4.9, 0.7]
    assert (x.query("first=='mix70'").gain_change < 0).all()


def test_positions_and_later_loss():
    x = pd.read_csv(HERE / "issue_times/tables/balanced.csv").query("epoch==16")
    keys = ["source", "mode", "seed", "fold", "evaluated"]
    assert x.groupby(keys).later.nunique().eq(1).all()
    d = x.drop_duplicates(keys)
    assert len(d) == 2 * 4 * 3 * 4 * 4
    for q, percent, contrast, midnight in [
        ("sense", [5.5, 4.6, -1.0], -1.15, [10.32, 9.93]),
        ("uci", [7.4, 5.8, -1.1], -1.25, [9.25, 8.56]),
    ]:
        z = d[d.source == q]
        m = z.groupby("mode").later.mean()
        v = m[["issue_clock", "target_lead", "target_clock"]].to_numpy()
        np.testing.assert_allclose((100 * (v / m.issue_lead - 1)).round(1), percent)
        assert np.round(v[2] - v[0] - v[1] + m.issue_lead, 2) == contrast
        np.testing.assert_allclose(
            z[z.evaluated == "00:00"]
            .groupby("mode")
            .later.mean()
            .loc[["issue_clock", "issue_lead"]]
            .round(2),
            midnight,
        )

"""Verify the comparison from unrounded, anonymous aggregate scores on CPU."""

import comparison as c
import numpy as np
import pandas as pd
from bolt_checks import stopping


def read(key):
    return pd.read_csv(c.TABLES / (key + ".csv"))


def test_paired_errors():
    v = c.compare()
    pd.testing.assert_frame_equal(v.reset_index(drop=True), read("paired_errors"))
    assert len(v) == 70 and v.groupby(["data", "comparison", "share"]).size().eq(5).all()
    np.testing.assert_allclose(v.prediction - v.measured, v.ho_error - v.tr_error, atol=1e-8)
    np.testing.assert_allclose(
        v[["zero_error", "linear_error", "full_error", "abs_error"]].mean(),
        [4.4255, 1.3629, 1.2073, 0.1683],
        atol=0.00006,
    )
    assert (v.paired_difference > 0).sum() == 46
    assert (v.flagged == v.linear_flagged).all()
    assert (v.flagged.sum(), v.observed.sum(), sum(v.flagged & v.observed)) == (13, 12, 11)
    assert (v.loc[v.flagged & ~v.observed, "share"] == 90).all()
    assert v.loc[v.flagged & ~v.observed, "withheld"].abs().max() < 1


def test_issue_choice():
    v = c.compare().query("comparison=='bolt_time' and epoch==16")
    a = c.choices(v)
    pd.testing.assert_frame_equal(a, read("choices"))
    assert a.correct.tolist() == [2, 6, 6, 6, 7, 7]
    np.testing.assert_allclose(
        a.excess, [7.10626, 0.17513, 1.21205, 0.17513, 0.07830, 0.07830], atol=0.00001
    )
    assert (v.baseline > 0).all()
    np.testing.assert_allclose(
        v[["ho_error", "tr_error", "full_error"]].abs().mean(), [4.86, 2.53, 3.03], atol=0.005
    )


def test_one_fit():
    a = c.onefit()
    pd.testing.assert_frame_equal(a, read("matched_budget"))
    assert len(a) == 200 and a.truth.sum() == 48
    assert a.balanced.min() > 0
    for name, predicted, target in [
        ("direct", a.withheld, 0.066),
        ("projection", a.balanced, 0.039),
    ]:
        excess = np.where(predicted * a.other_withheld < 0, abs(a.other_withheld), 0.0)
        np.testing.assert_allclose(a[name + "_excess"], excess)
        assert np.isclose(excess.mean(), target, atol=0.0005)
    clear = a.truth & (a.other_reused.abs() > 1) & (a.other_withheld.abs() > 1)
    assert clear.sum() == 38
    assert (clear & ~a.projection_flag).sum() == 8
    assert (clear & ~a.direct_flag).sum() == 2
    for _, g in a.groupby(["data", "epoch", "share"]):
        assert len(g) == 5 and g.fold.nunique() == 5
        for j, r in g.iterrows():
            rest = g.drop(index=j)
            np.testing.assert_allclose(
                [r.other_reused, r.other_withheld], [rest.reused.mean(), rest.withheld.mean()]
            )
    for k, err, miss, extra in [
        ("direct", 2.114, 8, 12),
        ("projection", 1.638, 15, 10),
        ("linear", 1.875, 15, 10),
    ]:
        f = a[k + "_flag"]
        assert sum(a.truth & ~f) == miss and sum(~a.truth & f) == extra
        assert abs(a[k + "_error"].mean() - err) < 0.00051


def test_repeated_reversals():
    r = read("reversal_checks")
    assert len(r) == 24 and (r.reused < 0).all() and (r.withheld > 0).all()
    for col in ("joint14", "joint28"):
        assert r[col].between(0, 1).all()
        np.testing.assert_allclose(3999 * r[col], np.round(3999 * r[col]))
    a = r.query("score=='cr'").set_index(["data", "rep"]).sort_index()
    b = read("study_repeat").query("epoch==16").set_index(["data", "rep"]).sort_index()
    pd.testing.assert_frame_equal(a[["reused", "withheld"]], b[["reused", "withheld"]])
    assert (a.positive_gap >= a.early_to_late).all()
    assert a.early_to_late.tolist() == [33, 44, 39, 44, 37, 39, 36, 33]
    np.testing.assert_allclose(
        a.groupby("data")[["reused", "withheld"]].mean(), [[-3.1, 4.9], [-6.0, 3.2]], atol=0.05
    )


def test_timing():
    t = read("training_seconds")
    assert len(t) == 50 and t.seconds_16.min() > 0
    np.testing.assert_allclose(
        t.groupby(["data", t.share != 50]).seconds_16.mean(), [4.3, 7.1, 4.5, 7.9], atol=0.05
    )


def test_schedules():
    for src, n, epochs, want in [
        ("sense", 993, [4, 4, 4, 4, 2], [2.7, 1.8, 10.2]),
        ("uci", 1200, [2, 6, 6, 1, 5], [5.1, 3.9, 11.7]),
    ]:
        gaps = []
        for mode in ["default", "stop"]:
            f = read(f"bolt_{src}_{mode}_folds")
            assert f.n_test.sum() == n and len(f) == 5
            assert (f.n_train + f.n_test + f.n_val == n).all()
            assert f.share.between(0.694, 0.706).all()
            if mode == "stop":
                assert f.epoch.tolist() == epochs and f.n_val.sum() == n
            else:
                assert f.n_val.sum() == 0
            s = read(f"bolt_{src}_{mode}_scores")
            np.testing.assert_allclose(s.reused, c.gain(s.train_a, s.train_b))
            np.testing.assert_allclose(s.withheld, c.gain(s.held_a, s.held_b))
            np.testing.assert_allclose(s.gap, s.withheld - s.reused)
            np.testing.assert_allclose(s["mean"], (s.held_a + s.held_b) / 2)
            assert (s.withheld > 0).all() and ((s.reused < 0) == (s.setting == "matched16")).all()
            gaps += s.gap.tolist()
        np.testing.assert_allclose(gaps, want, atol=0.05)


def test_stopping():
    assert stopping([2, 1, 1, 1] + [0] * 12) == 2
    assert stopping([2, 3, 1, 2, 2] + [0] * 11) == 3
    assert stopping(list(range(16, 0, -1))) == 16

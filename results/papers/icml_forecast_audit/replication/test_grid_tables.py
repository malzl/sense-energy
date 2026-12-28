"""Cross-check aggregate results without requiring any original meter records."""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import bias
import grid_table
import grid_view

ROOT = Path(__file__).parent
KEYS = ["model", "src", "decay", "schedule"]


def table(name):
    return pd.read_csv(ROOT / f"tables/grid_{name}.csv")


def test_all_comparisons():
    s = table("selected")
    f = table("fixed")
    v = table("folds")
    ex = set(
        itertools.product(
            grid_view.MODELS, ["sense", "uci"], ["flat", "linear"], grid_view.SCHEDULES
        )
    )
    assert set(map(tuple, s[KEYS].values)) == ex
    assert len(s) == 280 and not s.duplicated(KEYS).any()
    assert len(v) == 1400 and not v.duplicated(KEYS + ["fold"]).any()
    assert not f.duplicated(KEYS + ["rate", "epoch"]).any()
    init = f.query("epoch==0")
    fit = f.query("epoch>0")
    assert len(init) == len(ex) and len(fit) == 5600
    assert set(map(tuple, init[KEYS].values)) == ex
    assert np.abs(init.gap).max() < 1e-5
    assert set(map(tuple, fit[KEYS + ["rate", "epoch"]].values)) == {
        (*k, r, e)
        for k in ex
        for r in (1e-6, 1e-5, 1e-4, 1e-3)
        for e in (1, 2, 4, 8, 16)
    }
    assert (5 - fit.folds).sum() == v.n_invalid.sum()
    assert (fit.folds.eq(5) == fit.gap.notna()).all()
    assert (s.targets == s.src.map({"uci": 2400, "sense": 1986})).all()
    assert (s.later_targets == s.src.map({"uci": 27760, "sense": 19950})).all()
    assert not ((v.model.isin(["patch", "linear"])) & (v.epoch == 0)).any()
    assert (v.steps == v.epoch * ((v.train_records + 127) // 128)).all()


def test_reported_ratios():
    for name in ("selected", "fixed", "optima"):
        z = table(name).dropna(subset=["gap"])
        for k in ["train", "held"] if name == "fixed" else ["train", "held", "later"]:
            np.testing.assert_allclose(
                z[k],
                100 * (1 - z[k + "_midnight"] / z[k + "_early"]),
                rtol=1e-7,
                atol=2e-6,
            )
            assert (z[k + "_lo"] <= z[k + "_hi"]).all()
        np.testing.assert_allclose(z.gap, z.held - z.train, rtol=1.0e-7, atol=2.0e-6)
        assert np.array_equal(z.reversal, z.train * z.held < 0)
        if name != "fixed":
            assert np.array_equal(z.later_reversal, z.train * z.later < 0)


def test_joint_selection():
    v = table("folds")
    s = table("selected").set_index(KEYS)
    by_fold = ["model", "src", "fold"]
    a = table("choices").set_index(by_fold)
    assert len(a) == 70 and len(table("optima")) == 14
    np.testing.assert_allclose(
        a.validation.sort_index(), v.groupby(by_fold).validation.min(), rtol=1.0e-8
    )
    mean = (v.validation * v.validation_records).groupby(
        [v[c] for c in KEYS]
    ).sum() / v.groupby(KEYS).validation_records.sum()
    np.testing.assert_allclose(s.validation.sort_index(), mean, rtol=1e-8)
    assert (
        s.unchanged.sort_index() == v.epoch.eq(0).groupby([v[c] for c in KEYS]).sum()
    ).all()
    f = table("fixed").dropna(subset=["gap"])
    f = f.loc[~((f.epoch == 0) & f.model.isin(["patch", "linear"]))]
    assert (s.validation.sort_index() <= f.groupby(KEYS).validation.min() + 1e-6).all()


def test_matched_schedule_contrasts():
    s = table("selected").set_index(KEYS)
    c = table("contrasts")
    assert len(c) == 168
    for row in c.itertuples():
        a = s.loc[row.model, row.src, row.decay, row.first]
        b = s.loc[row.model, row.src, row.decay, row.second]
        for k in ["gap", "later"]:
            np.testing.assert_allclose(
                getattr(row, k + "_diff"), a[k] - b[k], rtol=1.0e-7, atol=2.0e-6
            )


def test_appendix_table():
    assert grid_table.make() in (ROOT.parent / "supplements.tex").read_text()


def test_policy_comparisons():
    keys = KEYS[:3]
    x = table("selected").set_index(KEYS)
    p = table("policy").set_index(keys, verify_integrity=True).sort_index()
    e = x.xs("early", level="schedule").sort_index()
    m = x.xs("late", level="schedule").sort_index()
    assert len(p) == 28
    assert p.index.equals(e.index) and p.index.equals(m.index)
    for k in ("", "_lo", "_hi"):
        np.testing.assert_allclose(p["same" + k], e["later" + k], atol=2e-7)
    np.testing.assert_allclose(p.same + p.extra, p.combined, atol=2e-7)
    np.testing.assert_allclose(
        p.combined, 100 * (1 - m.later_midnight / e.later_early), atol=2e-7
    )
    np.testing.assert_allclose(
        p.at_midnight, 100 * (1 - m.later_midnight / e.later_midnight), atol=2e-7
    )
    for k in ("same", "extra", "combined", "at_midnight"):
        assert (p[k + "_lo"] <= p[k + "_hi"]).all()


def test_interactive_page():
    """The page shows the bias reported in the paper for every complete setting and for every share of dates."""
    page = grid_view.render(ROOT / "tables")
    data = json.loads(page.split("const data=", 1)[1].split(";\nconst $=", 1)[0])
    chosen = pd.DataFrame(data["selected"]).query("schedule == 'early'")
    assert len(chosen) == 28
    for r in chosen.itertuples():
        b = bias.one("bias", study="grid", src=r.src, model=r.model, trained="early", setting=f"validated {r.decay}")
        np.testing.assert_allclose([r.bias, r.bias_lo, r.bias_hi], [b.value, b.lo, b.hi], rtol=1.0e-6)
    # The in-sample backtest favours the update only if the held-out benefit exceeds the bias (Equation 11).
    fixed = pd.DataFrame(data["fixed"]).query("folds == 5 and epoch > 0")
    assert len(fixed) == 5600
    clear = (fixed.held - fixed.bias).abs() > 1e-3
    assert clear.mean() > 0.99 and (np.sign(fixed.train) == np.sign(fixed.held - fixed.bias))[clear].all()
    shares = pd.DataFrame(data["shares"]).set_index("dates")
    inner = [f"b{w}" for w in (10, 30, 50, 70, 90)]
    assert len(shares) == 84 and (shares.loc["at_1630", inner] > 0).all(None) and (shares.loc["at_midnight", inner] < 0).all(None)
    assert "gap" not in page.replace("gap:14px", "")

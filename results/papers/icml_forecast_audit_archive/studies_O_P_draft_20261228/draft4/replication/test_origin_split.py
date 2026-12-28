"""The bias by training origin must agree with the pooled comparisons and with the text."""

import bias
import numpy as np
import origin_split as o
import pandas as pd


def test_groups_of_dates_lean_towards_their_own_origin():
    d = o.dates()
    assert d.shape == (5 + 5 + 7, 10) and d.notna().all().all()
    early, late, pooled = (d.loc[k] for k in ("at_1630", "at_midnight", "all"))
    assert early.min().min() > 0 > late.max().max()
    assert (pooled.loc[0] < 0).all() and (pooled.loc[100] > 0).all()
    inner = pooled.loc[early.index]
    assert ((inner < early) & (inner > late)).all().all()  # the pooled bias lies between the two groups


def test_separately_trained_models_lean_both_ways():
    d = bias.pick(bias.ALL, study="grid")
    early, late, windows = (d[d.trained == k] for k in ("early", "late", "windows"))
    assert len(early) == len(late) == len(windows) == 28
    assert (early.bias_lo > 0).all() and (late.bias < 0).all() and (late.bias_hi < 0).sum() == 25
    assert windows.bias.abs().max() < 1.5


def test_targets_recombine_to_the_comparison():
    d = o.targets()
    pooled = d.xs("all", level="half")
    ref = bias.pick(bias.ALL, study="domains").assign(arm=lambda q: q.trained.map({"early": "fixed", "both": "alternate"}))
    ref = ref.set_index(["arm", "setting", "model", "src"])
    assert len(pooled) == 288
    for mine, theirs in (("value", "bias"), ("lo", "bias_lo"), ("hi", "bias_hi")):
        np.testing.assert_allclose(pooled[mine], ref[theirs].reindex(pooled.index), atol=2e-3, rtol=2e-3)


def test_alternating_within_a_target_shrinks_both_halves():
    d = o.targets()
    for stage in o.STAGES:
        a = d.loc[("alternate", stage)]
        one = d.loc[("fixed", stage)].xs("all", level="half").value
        e, u = (a.xs(h, level="half").value for h in ("first_early", "first_update"))
        assert len(one) == len(e) == len(u) == 24
        if stage == "1":
            assert (e > 0).all() and (u < 0).sum() == 23
        elif stage in ("4", "8", "16", "selected"):
            assert (e.abs() < one).all() and (u.abs() < one).all()
    a = d.loc[("alternate", "selected")]
    e, u = (a.xs(h, level="half").value for h in ("first_early", "first_update"))
    assert (e > u).sum() == 21
    halves = pd.concat([e, u]).abs()
    assert halves.median() < 1.5 and halves.max() < 13


def test_tables_are_in_the_paper():
    o.check()

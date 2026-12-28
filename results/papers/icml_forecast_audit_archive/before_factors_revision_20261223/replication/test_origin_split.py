"""The split by training origin must agree with the published pooled estimates and with the text."""

from pathlib import Path

import numpy as np
import pandas as pd

import origin_split as o

HERE = Path(__file__).parent
PRETRAINED = ["bolt_tiny", "bolt_mini", "c2", "c2_lora", "ttm"]


def test_halves_recombine_to_the_exposure_table():
    ref = pd.read_csv(HERE / "tables/exposure.csv").query("first == 'early'")
    ref = ref.set_index(["model", "decay", "src"])
    d = o.dates()
    for schedule, column in [("early", "gap_first"), ("balanced", "gap_second")]:
        a = d.loc[schedule].xs("all", level="half")
        assert len(a) == 28
        for mine, theirs in [("value", ""), ("lo", "_lo"), ("hi", "_hi")]:
            np.testing.assert_allclose(a[mine], ref[column + theirs].reindex(a.index), atol=1e-6)


def test_each_half_of_the_dates_leans_towards_its_own_origin():
    d = o.dates().loc["balanced"]
    early, late = d.xs("at_1630", level="half"), d.xs("at_midnight", level="half")
    pooled = d.xs("all", level="half")
    assert len(early) == len(late) == 28
    assert (early.lo > 0).all() and (late.hi < 0).all()
    assert ((pooled.lo < 0) & (pooled.hi > 0)).all()
    medians = [early.value.median(), late.value.median(), pooled.value.abs().median()]
    np.testing.assert_allclose(np.round(medians, 1), [6.1, -5.6, 0.4])
    assert [round(v, 1) for v in (early.value.min(), early.value.max())] == [2.6, 19.3]
    assert [round(v, 1) for v in (late.value.min(), late.value.max())] == [-14.8, -1.2]
    raw = pd.read_csv(HERE / "tables/exposure_halves.csv")
    own = raw.query("schedule == 'balanced' and metric == 'own_minus_other'")
    assert len(own) == 28 and (own.lo > 0).all()
    control = raw.query("schedule == 'early' and metric == 'gap_difference'")
    assert len(control) == 28 and ((control.lo < 0) & (control.hi > 0)).all()


def test_separately_trained_models_lean_both_ways():
    g = pd.read_csv(HERE / "tables/grid_selected.csv")
    early, late, windows = (g[g.schedule == s] for s in ("early", "late", "sampled"))
    assert len(early) == len(late) == len(windows) == 28
    assert (early.gap_lo > 0).all() and (late.gap_hi < 0).all()
    assert ((windows.gap_lo > 0) | (windows.gap_hi < 0)).sum() == 2
    values = [early.gap.median(), late.gap.median(), windows.gap.median()]
    np.testing.assert_allclose(np.round(values, 1), [5.4, -3.6, 0.3])


def test_alternating_within_a_target_shrinks_both_halves():
    d = o.targets()
    est = pd.read_csv(HERE / "domains/tables/estimates.csv", dtype={"stage": str})
    est = est[est.metric == "gap_pp"].set_index(["arm", "stage", "model", "source"])
    pooled = d.xs("all", level="half")
    assert len(pooled) == 288
    np.testing.assert_allclose(pooled.value, est.value.reindex(pooled.index), atol=1e-6)
    np.testing.assert_allclose(pooled.lo, est.lo.reindex(pooled.index), atol=1e-6)
    for stage in o.STAGES:
        a = d.loc[("alternate", stage)]
        one = d.loc[("fixed", stage)].xs("all", level="half").value
        e = a.xs("first_early", level="half").value
        u = a.xs("first_update", level="half").value
        if stage == "1":
            assert ((e > 0) & (u < 0)).all()
        elif stage in ("4", "8", "16", "selected"):
            assert (e.abs() < one).all() and (u.abs() < one).all()
    a = d.loc[("alternate", "selected")]
    halves = pd.concat([a.xs(h, level="half").value for h in ("first_early", "first_update")])
    assert round(halves.abs().median(), 2) == 0.65 and round(halves.abs().max(), 1) == 7.5


def test_tables_are_in_the_paper():
    o.check()

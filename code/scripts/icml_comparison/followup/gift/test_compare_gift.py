"""Checks of the published numbers and interval arithmetic."""

import numpy as np
import pandas as pd
from compare_gift import DEFAULT, SIZES, score_support


def test_common_normalisation():
    size_cols = [f"{k}_{j}" for k in ("orig", "retrained") for j in SIZES]
    paper = pd.DataFrame([[0.10, 0.12, 0.15, 0.11, 0.12, 0.14]], columns=size_cols)
    board = pd.DataFrame([[0.200, 0.240, 0.300]], columns=list(SIZES.values()))
    q = score_support(paper, board, "CRPS").iloc[0]
    assert q.orig_lower < 2 < q.orig_upper
    assert q.orig_strict and q.orig_rounding and not q.retrained_rounding


def test_seattle_and_m_dense():
    p = pd.read_csv(DEFAULT / "table23_comparisons.csv").set_index("task")
    assert set(p[p.inconsistent].index) == {"loop_seattle/H/medium", "loop_seattle/H/long"}
    assert p.reversal.sum() == 5
    k = p[p.clear_reversal & ~p.inconsistent]
    assert len(k) == 4
    np.testing.assert_allclose(
        k.loc["loop_seattle/5T/medium", "change_pp"], 100 * (0.65 / 0.61 - 0.31 / 0.57)
    )
    assert set(k.horizon) == {"long", "medium"}
    assert set(k.dataset) == {"loop_seattle", "m_dense"}
    r = pd.read_csv(DEFAULT / "rounding.csv")
    v = r.loc[~r.inconsistent_crps & r.orig_strict & ~r.retrained_rounding]
    assert len(v) == 28 and set(v[v.metric == "MAPE"].task) == set(v[v.metric == "CRPS"].task)


def test_comparison_over_all_tasks():
    z = pd.read_csv(DEFAULT / "public_tasks.csv")
    x = pd.read_csv(DEFAULT / "public_summary.csv")
    assert len(z) == 97 and z.dataset.nunique() == 23
    x = x[(x.contrast == "difference") & (x.unit == "task")].set_index("sample")
    a = z[z.overlap_group == "table23"]
    b = z[z.overlap_group == "other_dataset"]

    def discrepancy(frame):
        return np.prod(np.exp(frame.public_LS) / np.exp(frame.paper_LS)) ** (1 / len(frame))

    pct = 100 * (1 - discrepancy(a) / discrepancy(b))
    np.testing.assert_allclose(pct, x.loc["all", "ratio_of_ratios_reduction_pct"], atol=1e-6)
    assert round(pct, 2) == 17.54
    assert round(x.loc["omit_Seattle_m_dense", "ratio_of_ratios_reduction_pct"], 2) == -0.98

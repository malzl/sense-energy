"""Dense score and paired-sensitivity normalization on unequal and missing site-days."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/hospital_forecast"))
from special_day_dense_scores import COLS, compare, summarize


def test_dense_paired_signed_site_ratio_and_pooled_interval_coverage():
    dates = pd.date_range("2025-06-01", periods=5, freq="14D")
    ref = np.zeros((5, 2, len(COLS)))
    ref[:, 0, :2] = [3, 10.0]
    ref[:, 1, :2] = [2, 100.0]
    alt = ref.copy()
    alt[:, 0, 3] = 2
    alt[:, 1, 3] = -4
    alt[:, 1, 5] = 1
    summary = summarize(alt.sum(axis=0))
    assert np.isclose(summary["site_bias"], 8)
    assert np.isclose(summary["coverage80"], 80)
    pairs = list(compare("main", dates, {"a": alt, "b": ref}, [("a", "b")], "all", "all"))
    by_metric = {row["metric"]: row for row in pairs}
    assert by_metric["site_bias"]["leave_one_date_min"] == 8
    for m in ["change", "lo", "hi", "leave_one_date_max"]:
        assert np.isclose(by_metric["coverage80"][m], -20)
    assert by_metric["coverage80"]["blocks14"] == 5


def test_leave_one_date_holds_sites_fixed_for_strata_with_sparse_meters():
    dates = pd.date_range("2025-06-01", periods=2)
    ref = np.zeros((2, 2, len(COLS)))
    ref[:, 0, :2] = [1, 1]
    ref[0, 1, :2] = [1, 1]
    rows = list(compare("main", dates, {"a": ref, "b": ref}, [("a", "b")], "all", "all"))
    by_metric = {row["metric"]: row for row in rows}
    assert by_metric["site_ncrps"]["leave_one_date_usable"] == 1
    assert by_metric["coverage80"]["leave_one_date_usable"] == 2
    assert all(np.isnan(row["lo"]) for row in rows)

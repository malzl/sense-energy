"""Regressions for matched meter, site and trust evaluation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/hospital_forecast"))
from chronos3_hierarchy import (
    CONTEXT,
    cancellation,
    case_stats,
    original_history,
    sum_lower,
    summarize,
)


def test_original_history_uses_exactly_the_window_ending_at_issue():
    observed = np.full((CONTEXT + 2, 1), np.nan)
    observed[[0, CONTEXT - 1, CONTEXT + 1]] = 5
    origins = pd.DataFrame({"last": [CONTEXT - 1, CONTEXT], "j": [0, 0]})
    result = original_history(origins, observed, "meter", lead=1)
    assert result["total_slots"] == 2 * CONTEXT
    assert result["original_slots"] == 3


def test_direct_interval_and_bottom_up_errors_match_the_order_of_parent_rows():
    days = pd.to_datetime(["2025-01-01", "2025-01-16"])
    leaves = pd.DataFrame({"day": days.repeat(2), "meter": [10, 11] * 2, "trust": 1})
    parents = pd.DataFrame({"day": days[::-1], "trust": 1})
    observed = np.tile([[5.0], [15.0], [10.0], [25.0]], (1, 48))
    median = observed + np.array([[2], [-2], [-3], [3]])
    margins = np.repeat(median[:, :, None], 13, axis=2)
    margins[:, :, :6] -= 1
    margins[:, :, 7:] += 1
    stats = case_stats(leaves, "meter", observed, median, margins)
    meter = summarize("meter", "direct", stats)
    assert np.isclose(meter["nmae"], 100 * (5 / 15 + 5 / 40) / 2)
    assert np.isclose(meter["pooled_nmae"], 100 * 10 / 55)
    assert meter["coverage80"] == 0 and meter["width80_kwh"] == 2
    group = ["day", "trust"]
    aggregate = sum_lower(leaves, parents, group, observed)
    assert aggregate[:, 0].tolist() == [35, 20]
    parent = case_stats(parents, "trust", aggregate, sum_lower(leaves, parents, group, median))
    result = cancellation("trust", stats, parent, lead=1)
    assert result["cancelled_pct"] == result["lo"] == result["hi"] == 100

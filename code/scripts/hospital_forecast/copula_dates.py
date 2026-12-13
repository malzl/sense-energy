"""Archived pre-test forecasts sampled chronologically across the fitting and validation periods."""

import numpy as np
import pandas as pd


def historical_issues(issues):
    history = issues.loc[issues.split.isin(["train", "validation"])]
    # Select up to 100 distinct existing target dates across the available pre-test record.
    dates = np.unique(history.day)
    selected = dates[np.linspace(0, len(dates) - 1, min(len(dates), 100), dtype=int)]
    result = history[history.day.isin(selected)]
    first_issue = issues.loc[issues.split.eq("test"), "issue"].min()
    assert result.day.max() + pd.Timedelta(days=1) <= first_issue.tz_localize(None)
    return result

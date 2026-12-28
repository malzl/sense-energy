"""Extract the visits row of Fig. 1d (request of 22 December 2026: visits join the other rows).

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/current/fig1/visits_example.py

Visit estimates exist for 2024 only. The panel's 21 days (16 April to 7 May 2026) shifted back by
728 days (104 weeks) fall on the same weekdays, and the early May bank holiday on the matching
Monday (6 May 2024 for 4 May 2026). One row per day before the shifted issue, Thursday 2 May 2024:
median over the 23 linked sites of the day's visits in % of the site's mean on ordinary weekdays in
2024 (as Fig. 3c), with quartiles. As in the models (``hospital_rolling/features.visit_days``), a
day's total arrives at 16:30 on the next day, so the last known day is Wednesday 1 May.

Writes ``private/visits_example.csv`` (this machine, mode 600). No site is named.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "results/papers/clinical_forecasting/visits"))

from visits_data import paired_days  # noqa: E402

DAY = pd.Timedelta(1, unit="D")
SHIFT = 728 * DAY
FIRST, ISSUE_DAY = pd.Timestamp("2026-04-16"), pd.Timestamp("2026-04-30")


def main():
    days, holiday, _, _, visits = paired_days()
    assert visits.shape == (366, 23) and SHIFT % (7 * DAY) == 0 * DAY
    assert holiday[days.get_loc(pd.Timestamp("2026-05-04") - SHIFT)]
    ordinary = (days.weekday < 5) & ~holiday
    index = 100 * visits / visits[ordinary].mean(axis=0)
    dates = pd.date_range(FIRST, ISSUE_DAY - DAY)
    at = days.get_indexer(dates - SHIFT)
    assert (at >= 0).all() and not holiday[at].any()
    q = np.percentile(index[at], [25, 50, 75], axis=1)
    path = HERE / "private/visits_example.csv"
    pd.DataFrame(
        dict(panel_date=dates, date=days[at], sites=23, q25=q[0], median=q[1], q75=q[2])
    ).to_csv(path, index=False)
    os.chmod(path, 0o600)
    print(pd.read_csv(path).round(1).to_string(index=False))


if __name__ == "__main__":
    main()

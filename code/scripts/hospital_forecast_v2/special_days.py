"""Holiday study cases (protocol H1-H5): bank holidays, the first working day back and placebo days.

    .venv/bin/python code/scripts/hospital_forecast_v2/special_days.py prepare

Writes inputs/events.parquet (lead 1). Groups:
* holiday: every weekday bank holiday from 2 Jan 2023 to 4 May 2026 (29 dates);
* after: the first weekday after a holiday that is not itself a holiday;
* placebo: the same weekday one week before a holiday (skipped when that is a holiday).
``split`` is confirm for anchors before 1 June 2025 (never used in a Chronos-3 comparison) and
dev for the seven test-year holidays. ``period`` clusters Christmas to New Year and Easter.
A case needs the standard issue eligibility and at least 672 slots since the site's first
original reading; ``history`` records the slots available (capped by each arm's context).
"""

import sys

import numpy as np
import pandas as pd
from common import ISSUE_SLOT, OUT, bank_holidays, load_panel

FIRST, LAST, CONFIRM_END = "2023-01-02", "2026-05-04", "2025-06-01"


def period_of(d):
    d = pd.Timestamp(d)
    if (d.month == 12 and d.day >= 20) or (d.month == 1 and d.day <= 3):
        return f"christmas_{d.year if d.month == 12 else d.year - 1}"
    if d.month in (3, 4) and d.dayofweek in (0, 4):
        return f"easter_{d.year}"
    return f"single_{d.date()}"


def prepare():
    a, roster = load_panel()
    days = pd.DatetimeIndex(pd.to_datetime(a["day"]))
    slot = a["slot"]
    first_of = pd.Series(np.flatnonzero(slot == 0), index=days[slot == 0])
    hol = bank_holidays()
    anchors = hol[(hol >= FIRST) & (hol <= LAST)]
    rows = []
    for h in anchors:
        rows.append((h, "holiday", h))
        after = h + pd.Timedelta(days=1)
        while after.dayofweek >= 5 or after in hol:
            after += pd.Timedelta(days=1)
        rows.append((after, "after", h))
        before = h - pd.Timedelta(days=7)
        if before not in hol:
            rows.append((before, "placebo", h))
    ev = pd.DataFrame(rows, columns=["day", "group", "anchor"])
    ev = ev.drop_duplicates(["day", "group"]).reset_index(drop=True)
    counts = np.vstack(
        [
            np.zeros((1, a["y"].shape[1]), np.int32),
            np.cumsum(np.isfinite(a["y"]), axis=0, dtype=np.int32),
        ]
    )
    start_of = np.argmax(np.isfinite(a["y"]), axis=0)
    out = []
    for r in ev.itertuples():
        first = first_of[r.day]
        last = first_of[r.day - pd.Timedelta(days=1)] + ISSUE_SLOT
        for j in range(a["y"].shape[1]):
            if last - 335 < 0:
                continue
            week = counts[last + 1, j] - counts[last - 335, j]
            recent = counts[last + 1, j] - counts[last - 47, j]
            history = last + 1 - start_of[j]
            if week >= 269 and recent > 0 and history >= 672:
                out.append(
                    dict(
                        day=r.day,
                        group=r.group,
                        anchor=r.anchor,
                        j=j,
                        site=roster.site[j],
                        first=first,
                        last=last,
                        lead=1,
                        history=int(history),
                        observed=int(counts[first + 48, j] - counts[first, j]),
                    )
                )
    c = pd.DataFrame(out)
    c["split"] = np.where(c.anchor < CONFIRM_END, "confirm", "dev")
    c["period"] = c.anchor.map(period_of)
    c["clock_change"] = False
    (OUT / "inputs").mkdir(exist_ok=True)
    c.to_parquet(OUT / "inputs/events.parquet", index=False)
    print(
        c.groupby(["split", "group"])
        .agg(cases=("j", "size"), dates=("day", "nunique"), sites=("j", "nunique"))
        .to_string()
    )
    print(
        "periods",
        c.period.nunique(),
        "full-context holiday cases",
        int((c.group.eq("holiday") & c.history.ge(32768)).sum()),
    )


if __name__ == "__main__":
    {"prepare": prepare}[sys.argv[1]]()

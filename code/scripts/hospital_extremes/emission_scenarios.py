"""Change of demand in the emission scenarios of the IPCC, read from the runs at 2, 3 and 4 deg C of global warming.

Warming by scenario and period: IPCC, Sixth Assessment Report, Working Group I, Summary for Policymakers, Table SPM.1 (best
estimate and very likely range against 1850-1900). The weather of the test period stands for 1.5 deg C. Between the levels the
change is interpolated; above 4 deg C the step from 3 to 4 deg C is continued, and the row is marked. The range of a scenario comes from
its very likely range of warming only; the interval of the demand model is given at the best estimate.

    python emission_scenarios.py       reads rich_changes.csv, writes emission_scenarios.csv
"""

import numpy as np
import pandas as pd
from scenario_base import HOME

LEVELS = np.array([1.5, 2, 3, 4])


def read(level, y):
    y = np.r_[0, y]
    if level > 4:
        return y[-1] + (level - 4) * (y[-1] - y[-2])
    if level < 1.5:
        return (level - 1.5) * (y[1] - y[0]) / 0.5
    return np.interp(level, LEVELS, y)


def main():
    t = pd.read_csv(HOME / "rich_changes.csv")
    t = t[t.scenario.isin(["g2", "g3", "g4"]) & t.lead.eq(0) & t.issues.eq("own")]
    s, rows = pd.read_csv(HOME / "ipcc_warming.csv"), []
    for key, d in t.groupby(["model", "season", "days", "outcome", "group"], sort=False):
        d = d.set_index("scenario").reindex(["g2", "g3", "g4"])
        if d.change.isna().any():
            continue
        for r in s.itertuples():
            v = [read(x, d.change.to_numpy()) for x in (r.best, r.low, r.high)]
            band = [read(r.best, d[k].to_numpy()) for k in ("lo", "hi")]
            rows.append(
                (*key, r.scenario, r.period, r.best, *v, *sorted(band), r.best > 4 or r.high > 4)
            )
    e = pd.DataFrame(
        rows,
        columns=[
            "model",
            "season",
            "days",
            "outcome",
            "group",
            "scenario",
            "period",
            "warming",
            "change",
            "change_low_warming",
            "change_high_warming",
            "lo",
            "hi",
            "beyond_4",
        ],
    )
    e.to_csv(HOME / "emission_scenarios.csv", index=False)
    k = e[
        e.outcome.eq("mean")
        & e.group.eq("All sites")
        & ~e.scenario.eq("SSP1-1.9")
        & ~e.period.eq("2021-2040")
    ]
    print(
        k.pivot_table(
            index=["season", "days", "period", "scenario"],
            columns="model",
            values="change",
            sort=False,
        )
        .round(1)
        .to_string()
    )


if __name__ == "__main__":
    main()

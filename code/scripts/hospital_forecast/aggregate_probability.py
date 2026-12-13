"""Empirical distributions for bottom-up forecasts of a fixed trust or study-panel roster."""

import sys

import numpy as np
import pandas as pd
from design import DATES
from spatial import LEVELS
from uncertainty import input_rows, prob_stats


def run(study):
    out, models, f, _ = input_rows(study)
    f = f.loc[f.scheduled].copy()
    roster = pd.read_csv(out / "roster.csv")
    f["observed panel"] = "All study sites"
    boundary = pd.Timestamp(sorted(f.day.unique())[11]) + pd.Timedelta(days=1)
    rows = []
    for level in ["trust", "observed panel"]:
        for name, g in f.groupby(level):
            size = (
                len(roster)
                if level == "observed panel"
                else int(roster.organisation_name.eq(name).sum())
            )
            by_time = g.groupby(["day", "issue", "target_utc", "band"], sort=True)
            data = by_time[["actual", *models]].sum()
            data = data[by_time.size().eq(size)].reset_index()
            cal = data[data.day < boundary]
            test = data[data.issue.dt.tz_convert("Europe/London").dt.tz_localize(None) >= boundary]
            stats = dict(
                level=level,
                group=name,
                roster_sites=size,
                calibration_dates=cal.day.nunique(),
                calibration_intervals=len(cal),
                evaluation_dates=test.day.nunique(),
                evaluation_intervals=len(test),
            )
            if cal.day.nunique() < 4 or len(cal) < 48 or test.empty:
                rows.append(dict(**stats, status="insufficient complete-roster support"))
                continue
            errors = cal.actual.to_numpy()[:, None] - cal[models].to_numpy()
            shifts = np.quantile(errors, LEVELS, axis=0).T
            curves = np.empty((len(test), len(models), len(LEVELS)), dtype=np.float64)
            for band, ix in test.groupby("band").indices.items():
                sample = cal.band.eq(band)
                offsets = (
                    np.quantile(errors[sample], LEVELS, axis=0).T
                    if sample.sum() >= 24 and cal.loc[sample, "day"].nunique() >= 4
                    else shifts
                )
                curves[ix] = np.maximum(test.iloc[ix][models].to_numpy()[:, :, None] + offsets, 0)
            yt = test.actual.to_numpy()
            for i, m in enumerate(models):
                scores = prob_stats(curves[:, i, :], yt)
                rows.append(
                    dict(
                        **stats,
                        status="scored",
                        model=m,
                        crps_kwh=scores["crps"].mean(),
                        ncrps=100 * scores["crps"].sum() / yt.sum(),
                        coverage80=100 * scores["coverage80"].mean(),
                        width80_kwh=scores["width80"].mean(),
                        coverage90=100 * scores["coverage90"].mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(out / "aggregate_probability.csv", index=False)


if __name__ == "__main__":
    for study in sys.argv[1:] or DATES:
        run(study)

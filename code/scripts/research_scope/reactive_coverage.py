"""Screen the headroom panel for actual, coincident active and reactive meter channels.

Restricts to single-active-meter sites to avoid combining different supply
points. Prints coverage only. Billing boundaries require operator confirmation.
"""

import json

import pandas as pd
import pyarrow.parquet as pq

from sense_energy.analysis import estates
from sense_energy.config import PROCESSED_DIR
from sense_energy.data.loaders import find_source_file


def main() -> None:
    panel = pd.read_csv(estates.OUT_DIR / "heat_pump_headroom_panel.csv")
    sites = panel.loc[panel["headroom_status"] == "included", "site_code"]
    meters = pd.read_parquet(PROCESSED_DIR / "elec/meter/series_index.parquet")
    meters = meters[meters["site_code"].isin(sites) & meters["coverage_in_grid"].ge(0.1)]
    singles = meters[~meters["site_code"].duplicated(keep=False)]
    report = {"headroom_sites": len(sites), "single_active_meter_sites": len(singles), "years": {}}
    for year in (2023, 2024, 2025):
        start = pd.Timestamp(year=year, month=4, day=1, tz=estates.TZ)
        end = start + pd.DateOffset(years=1)
        periods = int((end - start).total_seconds() / 1800)
        rows = (
            pq.read_table(
                find_source_file(),
                columns=["site_code", "mpxn", "datetime", "reading_type", "consumption"],
                filters=[
                    ("mpxn", "in", singles["series_id"].tolist()),
                    ("energy_type", "=", "elec"),
                    ("datetime", ">=", start),
                    ("datetime", "<", end),
                    ("reading_type", "in", ["1", "8", "10"]),
                ],
            )
            .to_pandas()
            .drop_duplicates()
        )
        rows = rows.merge(
            singles[["series_id", "site_code"]].rename(columns={"series_id": "mpxn"}),
            on=["mpxn", "site_code"],
            validate="many_to_one",
        )
        # Exclude conflicting actuals for the same channel and interval.
        keys = ["mpxn", "datetime", "reading_type"]
        conflicts = rows.duplicated(keys, keep=False)
        rows = rows.loc[~conflicts]
        values = rows.pivot(
            index=["mpxn", "datetime"], columns="reading_type", values="consumption"
        )
        values = values.reindex(columns=["1", "8", "10"])
        paired = values["1"].gt(0) & values["8"].ge(0) & values["10"].ge(0)
        by_meter = paired.groupby(level="mpxn").sum()
        # A half-hour with zero reactive flow can be genuine. An entire year of
        # zeroes in both directions supplies no independent evidence on power factor.
        signal = (paired & values[["8", "10"]].max(axis=1).gt(0)).groupby(level="mpxn").any()
        report["years"][str(year)] = {
            "conflicting_rows_removed": int(conflicts.sum()),
            "any_paired_half_hours_sites": int((by_meter > 0).sum()),
            "paired_half_hours": int(paired.sum()),
            "paired_at_least_80pct_of_year_and_some_reactive_signal_sites": int(
                ((by_meter >= 0.8 * periods) & signal).sum()
            ),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

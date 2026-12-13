"""Repeat the full-record battery, plant, period and extreme-weather tables for one model."""

import sys

import pandas as pd

from sense_energy.analysis import forecast_record as record
from sense_energy.config import REPORTS_DIR
from sense_energy.experiments.forecast_probe import setup


def run(name):
    out = REPORTS_DIR / "foundation_comparison"
    cfg, panel = setup()
    forecasts = pd.read_parquet(out / f"record_{name}.parquet")
    orig = record.fa.OUT_DIR / "forecasts_record_ifs.parquet"
    # Verify all (site, target) keys against the reference schedule without a large sort.
    cols = ["target", "site_code"]
    key = pd.MultiIndex.from_frame(forecasts[cols])
    expected = pd.MultiIndex.from_frame(pd.read_parquet(orig, columns=cols))
    if (
        not key.is_unique
        or not expected.is_unique
        or len(key) != len(expected)
        or not key.isin(expected).all()
    ):
        raise ValueError("Full record keys differ")
    sd, bat = record.site_days(forecasts, panel)
    plant = set(pd.read_csv(record.ee.CHP_FILE).site_code)
    days = record.fa.day_table(panel, test_start=cfg["test_start"])
    record.by_period(sd, plant, days[["site_code", "day", "big_step"]]).to_csv(
        out / f"periods_{name}.csv", index=False
    )
    events = []
    for definition in record.EVENT_SETS:
        flags = record.event_flags(panel, definition)
        events.append(
            record.event_days(sd[sd.model.eq(name)], flags, plant).assign(definition=definition)
        )
        if definition == "catalogue":
            record.decision(bat[bat.model.eq(name)], flags).to_csv(
                out / f"battery_{name}.csv", index=False
            )
    pd.concat(events).to_csv(out / f"extremes_{name}.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1])

"""Local target-date classes for the two English hospital forecast cohorts."""

from datetime import timedelta

import numpy as np
import pandas as pd
from design import DATES, OUT

from sense_energy.analysis.special_days import SPECIAL_KINDS, day_class, special_calendar
from sense_energy.config import REPORTS_DIR
from sense_energy.data.strikes import strike_days

OUTSIDE = "outside 3 days"
REGIMES = ("strike", "heatwave", "cold_spell")
SOURCES = {
    "bank holiday": "https://www.gov.uk/bank-holidays",
    "national doctor strikes": "https://www.england.nhs.uk/publication/preparedness-for-potential-industrial-action-in-the-nhs/",
    "calendar convention": "code/src/sense_energy/analysis/special_days.py",
    "load forecasting comparator, Great Britain": "https://arxiv.org/abs/1409.2027",
    "load forecasting comparator, France": "https://arxiv.org/abs/1803.09590",
    "Met Office heatwave threshold": "https://weather.metoffice.gov.uk/learn-about/weather/types-of-weather/temperature/heatwave",
    "national heat and cold dates": "code/reports/weather_events/national_events.csv",
    "weather definitions": "code/src/sense_energy/analysis/weather_events.py",
}


def relative_days(days, event_dates, direct_label):
    """Distances in local calendar days. Zero belongs to the event, including its interior."""
    events = pd.DatetimeIndex(event_dates).unique().sort_values()
    stamps = pd.Series(days, index=days)
    calendar = pd.Series(events, index=events)
    previous = calendar.reindex(days, method="ffill")
    following = calendar.reindex(days, method="bfill")
    since = (stamps - previous).dt.days
    until = (following - stamps).dt.days
    before = until.fillna(np.inf)
    after = since.fillna(np.inf)
    distance = np.minimum(before, after)
    band = np.select(
        [
            distance == 0,
            distance > 3,
            before == after,
            (before < after) & (before == 1),
            before < after,
            after == 1,
        ],
        [direct_label, OUTSIDE, "equidistant", "1 day before", "2–3 days before", "1 day after"],
        default="2–3 days after",
    )
    return pd.DataFrame(
        {"since": since.astype("Int64"), "until": until.astype("Int64"), "band": band}, index=days
    )


def calendar_for(study):
    """One row per local target day, including dates outside the original forecast schedule.

    Calendar classes reproduce the existing special-day study. Separate ±3-day bands use
    elapsed calendar dates, including weekends. Strike and national weather bands are
    retrospective diagnostics. clean_normal requires the ordinary calendar class and absence
    of all four designated event families within three calendar days either side.
    """
    start, end = pd.to_datetime(DATES[study][-2:])
    days = pd.date_range(start, end)
    # Pad the lookup so that the last or first scored day may refer to another year's holiday.
    padded = special_calendar(str(start - timedelta(days=370)), str(end + timedelta(days=370)))
    named = padded.set_index("day")
    special = named.index[named.kind.isin(SPECIAL_KINDS)]
    dates = pd.DataFrame(index=days)
    dates["calendar_kind"] = named.kind.reindex(days).fillna("ordinary day")
    dates["calendar_name"] = named.name.reindex(days).fillna("")
    dates["calendar_class"] = day_class(dates.calendar_kind).str.removesuffix(" days")
    dates["weekend"] = days.dayofweek >= 5
    dates["weekday"] = days.day_name()
    dates["bank_holiday"] = dates.calendar_kind.eq("bank holiday")
    relatives = relative_days(days, special, "special")
    dates["days_since_special"] = relatives.since
    dates["days_to_special"] = relatives.until
    dates["proximity_band"] = relatives.band
    dates["previous_special_name"] = named.loc[special, "name"].reindex(days, method="ffill")
    dates["next_special_name"] = named.loc[special, "name"].reindex(days, method="bfill")

    weather = pd.read_csv(
        REPORTS_DIR / "weather_events/national_events.csv", parse_dates=["start", "end"]
    )
    strikes = strike_days()
    source_days = {"strike": strikes.date}
    for typ, key in [("heatwave", "heatwave"), ("cold spell", "cold_spell")]:
        runs = weather[weather.type.eq(typ)]
        source_days[key] = [d for r in runs.itertuples() for d in pd.date_range(r.start, r.end)]
    for key, events in source_days.items():
        relative = relative_days(days, events, "event")
        dates[key] = relative.band.eq("event")
        dates[key + "_band"] = relative.band
        dates["days_since_" + key] = relative.since
        dates["days_to_" + key] = relative.until

    # "Normal" in the established calendar can include strikes, extreme weather, or a nearby
    # holiday weekend. Keep it intact and expose this stricter reference set separately.
    bands = ["proximity_band", *(key + "_band" for key in REGIMES)]
    dates["clean_normal"] = dates.calendar_class.eq("normal") & dates[bands].eq(OUTSIDE).all(axis=1)
    dates["direct_event_types"] = dates[list(REGIMES)].sum(axis=1) + dates.calendar_class.eq(
        "special"
    )
    dates["event_types_within_3_days"] = dates[bands].ne(OUTSIDE).sum(axis=1)
    return dates.rename_axis("day").reset_index()


def run(study):
    cal = calendar_for(study)
    test = pd.read_parquet(
        OUT / study / "issues.parquet",
        columns=["split", "day", "scheduled", "holiday", "heatwave", "cold_spell"],
    )
    tested = test[test.split.eq("test")].drop(columns="split").drop_duplicates()
    enriched = tested.merge(
        cal, on="day", how="left", suffixes=("_manifest", ""), validate="one_to_one"
    )
    checks = [
        enriched.bank_holiday.eq(enriched.holiday),
        enriched.heatwave.eq(enriched.heatwave_manifest),
        enriched.cold_spell.eq(enriched.cold_spell_manifest),
    ]
    if not all(check.all() for check in checks):
        raise ValueError(f"{study} calendar disagrees with archived forecast flags")
    cal["original_manifest"] = cal.day.isin(tested.day)
    cal["original_scheduled"] = cal.day.isin(tested.loc[tested.scheduled, "day"])
    folder = OUT / study / "special_days"
    folder.mkdir(exist_ok=True)
    cal.to_csv(folder / "calendar.csv", index=False)


if __name__ == "__main__":
    for study in DATES:
        run(study)
    pd.DataFrame(SOURCES.items(), columns=["input", "source"]).to_csv(
        OUT / "special_days_sources.csv", index=False
    )

"""Chronological, issue-time replay of half-hourly import at English NHS clinical sites."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sense_energy.config import DATA_DIR, REPORTS_DIR
from sense_energy.experiments.features import _holiday_set

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research_scope"))
from meter_replay import original_readings

OUT = REPORTS_DIR / "hospital_forecast"
TZ = "Europe/London"
# Each split refers to local target dates. Leave a day between validation and first test issue.
DATES = {
    "main": ("2023-06-01", "2025-03-30", "2025-04-01", "2025-05-30", "2025-06-01", "2026-05-08"),
    "mobility": (
        "2024-04-01",
        "2024-09-29",
        "2024-10-01",
        "2024-10-30",
        "2024-11-01",
        "2024-12-31",
    ),
}
NONCLINICAL = {"Healthcare administration", "Healthcare Support Facility", "Unoccupied"}
INPATIENT = {
    "General acute hospital",
    "Community hospital (with inpatient beds)",
    "Mental Health (including Specialist services)",
    "Mental Health and Learning Disabilities",
    "Other inpatient",
    "Specialist hospital (acute only)",
    "Mixed service hospital",
}


def prepare(study):
    out = OUT / study
    out.mkdir(parents=True, exist_ok=True)
    start, fit_end, val_start, val_end, test_start, test_end = DATES[study]
    raw = pd.read_parquet(DATA_DIR / "processed/elec/site/wide_raw.parquet")
    site = pd.read_parquet(DATA_DIR / "interim/sites.parquet").set_index("site_code")
    clinical = site.site_use_type.notna() & ~site.site_use_type.isin(NONCLINICAL)
    grid = raw.index.tz_convert(TZ)
    day = grid.tz_localize(None).normalize()
    trained = (day >= start) & (day <= fit_end)
    eligible = raw.loc[trained].notna().mean().ge(0.85)
    candidates = eligible.index[eligible & clinical.reindex(eligible.index).fillna(False)]
    visits = pd.read_parquet(REPORTS_DIR / "updated_mobility/demand_hierarchy/panel.parquet")
    if study == "mobility":
        prior = visits[visits.day.between(start, fit_end)]
        linked = prior.groupby("site").visit_lag.count().loc[lambda n: n >= 60].index
        candidates = candidates.intersection(linked)
    source = raw[candidates]
    strict, _, _, _ = original_readings(DATA_DIR, source)
    y = pd.DataFrame(strict, index=raw.index, columns=candidates).where(lambda x: x >= 0)
    keep = y.loc[trained].notna().mean().ge(0.85) & y.loc[trained].median().gt(0)
    y = y.loc[:, keep]
    sites = y.columns
    meta = site.loc[sites, ["site_name", "site_use_type", "organisation_name"]].copy()
    meta["inpatient"] = meta.site_use_type.isin(INPATIENT)
    estate = (
        pd.read_parquet(DATA_DIR / "interim/eric_2023_24_site.parquet")
        .drop_duplicates("site_code")
        .set_index("site_code")
    )
    meta = meta.join(estate[["chp_units", "heat_pumps", "gas_kwh", "gas_to_elec"]])
    # Explicit positives win. Zero on both equipment fields is required to infer the gas-use proxy.
    meta["plant"] = np.select(
        [
            meta.chp_units.gt(0) & meta.heat_pumps.gt(0),
            meta.chp_units.gt(0),
            meta.heat_pumps.gt(0),
            meta.chp_units.eq(0) & meta.heat_pumps.eq(0) & meta.gas_kwh.gt(0),
            meta.chp_units.eq(0) & meta.heat_pumps.eq(0) & meta.gas_kwh.eq(0),
        ],
        [
            "CHP + heat pump",
            "CHP",
            "Heat pump",
            "Gas use, no reported CHP or heat pump",
            "No recorded gas or plant",
        ],
        default="Unknown",
    )
    meta.rename_axis("site").to_csv(out / "roster.csv")
    hist = y.ffill(limit=2).fillna(y.shift(336)).ffill().fillna(0)
    thermal = DATA_DIR / "interim/thermal"
    wx = pd.concat(
        [
            pd.read_parquet(p, columns=list(sites))
            for p in sorted(thermal.glob("issued_temp_*.parquet"))
        ]
    ).reindex(y.index)
    stamps = pd.read_parquet(
        thermal / "issued_daily.parquet", columns=["issued_run_utc"]
    ).reset_index()
    stamps = stamps[stamps.site_code.isin(sites) & stamps.issued_run_utc.notna()]
    gate = (
        pd.to_datetime(stamps.date) - pd.Timedelta(days=1) + pd.Timedelta(hours=16, minutes=30)
    ).dt.tz_localize(TZ)
    assert (stamps.issued_run_utc <= gate).all()
    # Missing forecast slots use the previous available issued path, then a fixed initial value.
    weather = wx.ffill().fillna(10).to_numpy("float32")
    hdays = pd.DatetimeIndex(pd.to_datetime(list(_holiday_set(range(2022, 2028)))))
    events = pd.read_csv(REPORTS_DIR / "extreme_events/events.csv", parse_dates=["start", "end"])
    event_days = {}
    for typ, grp in events[events.group.eq("all sites")].groupby("type"):
        event_days[typ] = set(t for r in grp.itertuples() for t in pd.date_range(r.start, r.end))
    scheduled = pd.date_range(test_start, test_end, freq="5D" if study == "main" else "D")
    extras = set(hdays) | set().union(*event_days.values())
    test_days = sorted(
        set(scheduled)
        | {d for d in extras if pd.Timestamp(test_start) <= d <= pd.Timestamp(test_end)}
    )
    splits = {
        "train": pd.date_range(start, fit_end, freq="2D" if study == "main" else "D"),
        "validation": pd.date_range(val_start, val_end, freq="2D" if study == "main" else "D"),
        "test": test_days,
    }
    roadvis = visits.set_index(["day", "site"])
    obs = pd.read_parquet(
        DATA_DIR / "interim/weather_daily.parquet", columns=["date", "site_code", "t_mean", "t_max"]
    ).set_index(["date", "site_code"])
    flags = y.notna().to_numpy()
    keys = []
    for split, dates in splits.items():
        for d in dates:
            pos = np.flatnonzero(day == d)
            issue = (d - pd.Timedelta(days=1) + pd.Timedelta(hours=16, minutes=30)).tz_localize(TZ)
            last = y.index.get_loc(issue.tz_convert("UTC") - pd.Timedelta(minutes=30))
            assert 46 <= len(pos) <= 50 and last < pos[0]
            eligible = (flags[last - 335 : last + 1].mean(axis=0) >= 0.8) & flags[
                last - 47 : last + 1
            ].any(axis=0)
            for j in np.flatnonzero(eligible):
                keys.append(
                    (
                        split,
                        d,
                        issue,
                        sites[j],
                        j,
                        last,
                        pos[0],
                        len(pos),
                        d in scheduled,
                        d in hdays,
                        d in event_days["heatwave"],
                        d in event_days["cold spell"],
                        wx.iloc[pos, j].notna().mean(),
                    )
                )
    k = pd.DataFrame(
        keys,
        columns=[
            "split",
            "day",
            "issue",
            "site",
            "j",
            "last",
            "first",
            "n",
            "scheduled",
            "holiday",
            "heatwave",
            "cold_spell",
            "weather_coverage",
        ],
    )
    idx = pd.MultiIndex.from_frame(k[["day", "site"]])
    k[["t_mean", "t_max"]] = obs.reindex(idx).to_numpy()
    for col in ["log_visits", "visit_lag", "visit_week", "usual_flow", "recent_flow"]:
        k[col] = roadvis[col].reindex(idx).to_numpy()
    if study == "mobility":
        k = k.dropna(subset=["visit_lag", "visit_week"]).reset_index(drop=True)
    k.to_parquet(out / "issues.parquet", index=False)
    slot = grid.hour.to_numpy() * 2 + grid.minute.to_numpy() // 30
    cal = np.stack(
        [
            np.sin(2 * np.pi * slot / 48),
            np.cos(2 * np.pi * slot / 48),
            np.sin(2 * np.pi * grid.dayofweek / 7),
            np.cos(2 * np.pi * grid.dayofweek / 7),
            day.isin(hdays),
        ],
        axis=1,
    ).astype("float32")
    np.savez(
        out / "panel.npz",
        y=y.to_numpy("float32"),
        hist=hist.to_numpy("float32"),
        weather=weather,
        calendar=cal,
        utc=y.index.asi8,
        slot=slot,
    )
    print(study, len(sites), k.groupby("split").size().to_dict(), flush=True)


def load(study):
    out = OUT / study
    a = dict(np.load(out / "panel.npz"))
    return out, pd.read_parquet(out / "issues.parquet"), a


def positions(k):
    offsets = np.arange(50)
    return np.minimum(
        k["first"].to_numpy()[:, None] + offsets, (k["first"] + k.n - 1).to_numpy()[:, None]
    ), offsets < k.n.to_numpy()[:, None]


if __name__ == "__main__":
    for study in DATES:
        prepare(study)

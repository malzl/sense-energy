"""Stage 1. Rebuild the original clinical cohort in a scratch directory and audit support."""

import io
import json
import sys
import tempfile
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
import build_panel as build  # noqa: E402
from common import DATA, DAYS, LEADS, NONCLINICAL, load_cases  # noqa: E402
from common import OUT as PANEL  # noqa: E402

OUT = ROOT / "results/experiments/clinical_review/profiles"
OUT.mkdir(exist_ok=True, parents=True)


def rebuild():
    # Keep the original relative path to the comparison roster. No changes to the archive.
    with tempfile.TemporaryDirectory(dir=PANEL.parent) as tmp:
        target = Path(tmp)
        previous = build.OUT
        try:
            build.OUT = target
            with redirect_stdout(io.StringIO()), warnings.catch_warnings():
                # Non-qualifying candidates include meters with no valid training totals.
                warnings.filterwarnings(
                    "ignore", message="All-NaN slice encountered", category=RuntimeWarning
                )
                build.main()
        finally:
            build.OUT = previous
        pd.testing.assert_frame_equal(
            pd.read_csv(PANEL / "roster.csv"), pd.read_csv(target / "roster.csv")
        )
        with np.load(PANEL / "panel.npz") as a, np.load(target / "panel.npz") as b:
            assert set(a.files) == set(b.files)
            for k in a.files:
                np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        for h in LEADS:
            pd.testing.assert_frame_equal(
                load_cases(h), pd.read_parquet(target / f"cases/d{h:02d}.parquet")
            )


def audit_source():
    source = ds.dataset(build.EXTERNAL)
    selection = ds.field("reading_type").isin(["1", "2", "3"])
    records = source.to_table(
        columns=["datetime", "site_code", "mpxn", "reading_type", "energy_type"], filter=selection
    ).to_pandas()
    frame = records[records.energy_type == "elec"]
    assert set(records.energy_type) == {"elec", "gas"}
    measured = frame[frame.reading_type == "1"]
    table = pd.read_parquet(DATA / "processed/elec/meter/series_index.parquet")
    sites = pd.read_parquet(DATA / "interim/sites.parquet")
    clinical = sites[sites.site_use_type.notna() & ~sites.site_use_type.isin(NONCLINICAL)]
    roster = pd.read_csv(PANEL / "roster.csv")
    assert set(roster.site) <= set(table.site_code) & set(clinical.site_code)
    assert set(table.series_id) == set(frame.mpxn)
    counts = [
        ("All sites in the extract", len(sites), None),
        ("Electricity or gas", records.site_code.nunique(), records.mpxn.nunique()),
        ("Half-hourly electricity", frame.site_code.nunique(), frame.mpxn.nunique()),
        (
            "Clinical use",
            table[table.site_code.isin(clinical.site_code)].site_code.nunique(),
            table.site_code.isin(clinical.site_code).sum(),
        ),
        ("Study cohort", len(roster), roster.meters.sum()),
    ]
    flow = pd.DataFrame(counts, columns=["step", "sites", "meters"])
    flow["meters"] = flow.meters.astype("Int64")
    flow.to_csv(OUT / "selection.csv", index=False)
    return dict(
        first_metered=str(measured.datetime.min().date()),
        last_metered=str(measured.datetime.max().date()),
        last_including_estimates=str(frame.datetime.max().date()),
        raw_import_records=len(frame),
        sites=len(roster),
        meters=int(roster.meters.sum()),
        trusts=roster.trust.str.strip().nunique(),
        regions=roster.region.nunique(),
        clinical_groups=dict(
            acute=int(roster.acute.sum()),
            other_inpatient=int((roster.inpatient & ~roster.acute).sum()),
            other_clinical=int((~roster.inpatient).sum()),
        ),
    )


def cohort():
    roster = pd.read_csv(PANEL / "roster.csv").sort_values("j")
    assert roster.j.tolist() == list(range(len(roster)))
    with np.load(PANEL / "panel.npz") as a:
        days = pd.DatetimeIndex(a["day"][::48])
        assert days.equals(pd.date_range(days[0], days[-1]))
        np.testing.assert_array_equal(a["slot"], np.tile(np.arange(48), len(days)))
        y = a["y"].reshape(len(days), 48, -1).astype(float)
        return (
            days,
            roster,
            y,
            a["holiday"][::48].astype(bool),
            a["clock_change"][::48].astype(bool),
        )


def calculate():
    rebuild()
    counts = audit_source()
    days, r, y, hol, clock = cohort()
    assert counts["last_metered"] == str(days[-1].date())
    observed = np.isfinite(y).sum(1)
    complete = (observed == 48) & ~clock[:, None]
    counts.update(
        first=str(days[0].date()),
        last=str(days[-1].date()),
        dates=len(days),
        clock_changes=int(clock.sum()),
        possible=int(y.size),
        valid=int(observed.sum()),
        ordinary_length_valid=int(observed[~clock].sum()),
        complete_site_days=int(complete.sum()),
        full_calendar_summers=[
            int(year)
            for year in days.year.unique()
            if len(days[(days.year == year) & days.month.isin([6, 7, 8])]) == 92
        ],
    )
    rows = []
    for label, (start, end) in {
        **DAYS,
        "summer 2025": ("2025-06-01", "2025-08-31"),
        "summer 2026": ("2026-06-01", "2026-08-31"),
    }.items():
        subset = (days >= start) & (days <= end) & ~clock
        for lead in LEADS:
            c = load_cases(lead)
            c = c[
                (c.day >= start)
                & (c.day <= end)
                & c.usable
                & c.eligible
                & ~c.clock_change
                & (c.observed > 0)
            ]
            idx = days.get_indexer(c.day)
            assert (idx >= 0).all()
            np.testing.assert_array_equal(c.observed, observed[idx, c.j])
            rows.append(
                dict(
                    period=label,
                    lead_day=lead,
                    start=start,
                    end=end,
                    calendar_days_in_panel=int(subset.sum()),
                    observed_slots=observed[subset].sum(),
                    complete_site_days=complete[subset].sum(),
                    eligible_sites=c.j.nunique(),
                    eligible_dates=c.day.nunique(),
                    eligible_site_days=len(c),
                    eligible_full_days=(c.observed == 48).sum(),
                    eligible_slots=c.observed.sum(),
                    eligible_holidays=c.loc[c.holiday, "day"].nunique(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "support.csv", index=False)
    monthly = []
    for month in days.to_period("M").unique():
        m = (days.to_period("M") == month) & ~clock
        p = observed[m].sum(0) / (48 * m.sum())
        monthly.append(
            dict(
                month=str(month),
                days=m.sum(),
                sites_with_readings=int((p > 0).sum()),
                sites_complete=(p == 1).sum(),
                coverage_pct=100 * p.mean(),
                complete_day_pct=100 * complete[m].mean(),
                valid_slots=observed[m].sum(),
            )
        )
    assert sum(x["valid_slots"] for x in monthly) == counts["ordinary_length_valid"]
    pd.DataFrame(monthly).to_csv(OUT / "monthly.csv", index=False, float_format="%.6f")
    (OUT / "cohort.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    calculate()

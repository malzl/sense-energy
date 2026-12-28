"""Audit quarterly KH03 coverage and publication dates. No individual records are written.

Run from the study checkout with .venv/bin/python code/scripts/hospital_profiles/beds.py
or supply --new path/to/kh03.zip. Requires pandas, openpyxl and pyarrow.
"""

import argparse
import io
import re
from pathlib import Path
from zipfile import ZipFile

import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "code/data"
PANEL = ROOT / "results/experiments/hospital_forecast_v2"
OUT = ROOT / "results/experiments/clinical_review/profiles"
KEYS = ["ods_code", "quarter_end"]
# First release of each quarterly return, different from the vintage of a revised workbook.
# The publication and revision fields in the local worksheets are checked separately.
RELEASE = {
    "2024-06-30": ("2024-08-22", "q1-202425"),
    "2024-09-30": ("2024-11-21", "q2-202425"),
    "2024-12-31": ("2025-02-20", "q3-202425"),
    "2025-03-31": ("2025-05-22", "q4-202425"),
    "2025-06-30": ("2025-08-21", "q1-202526"),
    "2025-09-30": ("2025-11-20", "q2-202526"),
    "2025-12-31": ("2026-02-19", "q3-202526"),
    "2026-03-31": ("2026-05-21", "q4-202526"),
}
LISTING = "https://www.england.nhs.uk/statistics/statistical-work-areas/bed-availability-and-%20occupancy/bed-data-overnight/"
TOL = 1e-4  # More than the accumulated rounding of 77 six-decimal specialties.


def link_roster():
    site = pd.read_csv(PANEL / "roster.csv")
    lookup = pd.read_parquet(
        DATA / "interim/nhs_activity_trusts.parquet", columns=["organisation_name", "ods_code"]
    )
    roster = site.merge(
        lookup, left_on="trust", right_on="organisation_name", how="left", validate="m:1"
    )
    assert roster.ods_code.notna().all()
    assert roster.site.nunique() == len(roster) == 77
    assert roster.ods_code.nunique() == roster.trust.nunique() == 18
    eric = pd.read_parquet(
        DATA / "interim/eric_2023_24_site.parquet", columns=["site_code", "trust_code"]
    )
    check = roster.merge(
        eric.drop_duplicates(), left_on="site", right_on="site_code", validate="1:1"
    )
    assert len(check) == 62 and check.ods_code.eq(check.trust_code).all()
    return roster


def counts(roster, codes):
    linked = roster.loc[roster.ods_code.isin(codes)]
    return dict(
        trusts=linked.ods_code.nunique(),
        linked_sites=len(linked),
        acute_sites=int(linked.acute.sum()),
    )


def read_archive_table(z, filename):
    payload = io.BytesIO(z.read(filename))
    if filename.endswith(".csv"):
        df = pd.read_csv(payload, dtype=object)
    else:
        df = pd.read_parquet(payload)
    blanks = df.isna().all(axis=1)
    df = df.loc[~blanks].rename(
        columns={
            "Organisation_Code": "ods_code",
            "Effective_Snapshot_Date": "quarter_end",
            "Number_Of_Beds": "occupied",
            "Sector": "sector",
            "Specialty": "specialty",
        }
    )
    df["quarter_end"] = pd.to_datetime(df.quarter_end, dayfirst=True, format="mixed").astype(
        "datetime64[ns]"
    )
    assert df.quarter_end.dt.is_quarter_end.all()
    # Some overnight sector counts are comma-separated strings, with literal NULL missing values.
    if not pd.api.types.is_numeric_dtype(df.occupied):
        df["occupied"] = pd.to_numeric(
            df.occupied.astype("string").str.replace(",", "", regex=False).replace("NULL", pd.NA)
        ).astype(float)
    cols = KEYS + ["sector" if "sector" in df else "specialty"]
    assert df[cols].notna().all().all() and not df.duplicated(cols).any()
    return df, int(blanks.sum())


def compare_archives(new, roster, start, end):
    rows = []
    overlap = {}
    with ZipFile(new) as nz, ZipFile(ROOT / "nhsbed.zip") as oz:
        tables = {Path(f).stem: f for f in nz.namelist() if f.endswith(".parquet")}
        old = {Path(f).stem: f for f in oz.namelist() if f.endswith((".csv", ".parquet"))}
        assert len(tables) == 4 and tables.keys() == old.keys()
        for name, f in tables.items():
            current, blanks = read_archive_table(nz, f)
            prior, old_blanks = read_archive_table(oz, old[name])
            cols = current.columns.drop("occupied").tolist()
            if not current.equals(prior):
                current = current.sort_values(cols, ignore_index=True)
                prior = prior.sort_values(cols, ignore_index=True)
            same = current.equals(prior)
            granularity = "sector" if "sector" in current else "specialty"
            mode = "overnight" if "overnight" in name else "day"
            selected = current[
                current.quarter_end.between(start, end) & current.ods_code.isin(roster.ods_code)
            ].copy()
            assert selected.occupied.notna().all() and selected.occupied.ge(0).all()
            assert selected.groupby(KEYS).size().eq(4 if granularity == "sector" else 77).all()
            overlap[mode, granularity] = selected
            rows.append(
                dict(
                    mode=mode,
                    breakdown=granularity,
                    rows=len(current),
                    earlier_rows=len(prior),
                    fresh_blank_rows=blanks,
                    earlier_blank_rows=old_blanks,
                    exact_normalised_match=same,
                    first_date=current.quarter_end.min(),
                    last_date=current.quarter_end.max(),
                    study_quarters=selected.quarter_end.nunique(),
                    matched_rows=len(selected),
                    **counts(roster, selected.ods_code),
                )
            )
    assert all(r["exact_normalised_match"] for r in rows), (
        "Archive content changed. Inspect the new version before reuse."
    )
    return pd.DataFrame(rows), overlap


def workbook_dates(filename):
    wb = openpyxl.load_workbook(
        DATA / "external/kh03_quarterly" / filename, read_only=True, data_only=True
    )
    dates = {}
    try:
        for cells in wb["NHS Trust by Sector"].iter_rows(max_row=15, values_only=True):
            fields = [x for x in cells if x is not None]
            if len(fields) == 2 and fields[0] in ("Published:", "Revised:"):
                value = re.sub(r"(\d+)(st|nd|rd|th) ", r"\1 ", str(fields[1]))
                dates[fields[0]] = pd.to_datetime(value, format="%d %B %Y")
    finally:
        wb.close()
    return dates["Published:"], dates.get("Revised:", pd.NaT)


def chronology(nhs):
    rows = []
    for q, source in nhs.groupby("quarter_end").source:
        assert source.eq(source.iloc[0]).all()
        pub, rev = workbook_dates(source.iloc[0])
        date, slug = RELEASE[q.strftime("%Y-%m-%d")]
        first = pd.Timestamp(date)
        prefix = "announcements/" if slug == "q2-202425" else ""
        link = f"https://www.gov.uk/government/statistics/{prefix}bed-availability-and-occupancy-data-for-{slug}"
        # The Q1 2025/26 workbook and NHS listing disagree. Use the later listed date.
        listed = {"q1-202425": "2024-11-21", "q1-202526": "2025-11-25"}.get(slug)
        # The archived Q3 2024/25 file is the original February workbook, not the later revision.
        revised = pd.Timestamp(listed) if listed else pd.NaT
        asof = max(d for d in (first, pub, rev, revised) if pd.notna(d)) + pd.Timedelta(1, unit="D")
        assert asof > first > q
        rows.append(
            dict(
                quarter_end=q,
                first_published=first,
                publication_lag_days=(first - q).days,
                workbook_published=pub,
                workbook_revised=rev,
                listing_revision_for_revised_file=revised,
                eligible_from=asof,
                source=source.iloc[0],
                release_url=link,
                revision_index=LISTING,
            )
        )
    return pd.DataFrame(rows)


def aggregate_checks(sense, nhs):
    rows = []

    def record(label, left, right):
        pair = pd.concat([left, right], axis=1, join="inner").dropna()
        residual = (pair.iloc[:, 0] - pair.iloc[:, 1]).abs()
        for q, errors in residual.groupby(level="quarter_end"):
            rows.append(
                dict(
                    comparison=label,
                    quarter_end=q,
                    matched_trusts=len(errors),
                    within_rounding=int(errors.le(TOL).sum()),
                    max_absolute_difference_beds=errors.max(),
                )
            )

    for mode in ("day", "overnight"):
        sector = sense[mode, "sector"]
        by_sector = sector.groupby(KEYS).occupied.sum()
        by_spec = sense[mode, "specialty"].groupby(KEYS).occupied.sum()
        assert by_sector.index.equals(by_spec.index)
        record(mode + " sector sum vs specialty sum", by_sector, by_spec)
    sector = sense["overnight", "sector"]
    by_sector = sector.groupby(KEYS).occupied.sum()
    by_spec = sense["overnight", "specialty"].groupby(KEYS).occupied.sum()
    official = nhs.set_index(KEYS)
    total = official[official.sector.eq("Total")].occupied
    record("overnight sector sum vs NHS total", by_sector, total)
    record("overnight specialty sum vs NHS total", by_spec, total)
    record(
        "overnight general and acute vs NHS",
        sector[sector.sector.eq("General & Acute")].set_index(KEYS).occupied,
        official[official.sector.eq("General & Acute")].occupied,
    )
    return pd.DataFrame(rows)


def asof_coverage(nhs, timetable, roster, cases):
    # Average annual occupancy would require quarter-length weights. We only assess matchability.
    test = cases.loc[
        cases.split.eq("test") & cases.eligible & ~cases.clock_change & cases.observed.gt(0)
    ]
    assert len(test) == 25206 and test.observed.sum() == 1199016
    linked = test.merge(roster[["site", "ods_code", "acute"]], on="site", validate="m:1")
    left = linked.sort_values("issue")
    # A revision can appear after a newer quarter's release. Select the most recent
    # already public quarter, never step backwards when an older release is revised.
    calendar = timetable.sort_values(["eligible_from", "quarter_end"]).drop_duplicates(
        "eligible_from", keep="last"
    )
    calendar = calendar[calendar.quarter_end.eq(calendar.quarter_end.cummax())]
    dated = pd.merge_asof(
        left, calendar[["quarter_end", "eligible_from"]], left_on="issue", right_on="eligible_from"
    )
    assert (dated.eligible_from <= dated.issue).all() and (dated.quarter_end < dated.issue).all()
    assert dated.quarter_end.is_monotonic_increasing
    unique_issues = dated[["issue", "quarter_end"]].drop_duplicates()
    for issue, q in unique_issues.itertuples(index=False):
        assert q == timetable.loc[timetable.eligible_from.le(issue), "quarter_end"].max()
    timeline = dated.groupby("quarter_end", as_index=False).agg(
        first_target=("day", "min"),
        last_target=("day", "max"),
        target_dates=("day", "nunique"),
        eligible_site_days=("day", "size"),
        scored_half_hours=("observed", "sum"),
    )
    timetable["used_for_test"] = timetable.quarter_end.isin(timeline.quarter_end)
    rows = []
    for category, d in nhs.groupby("sector"):
        assert not d.duplicated(KEYS).any()
        assert d.occupied.ge(0).all() and d.occupied.le(d.available).all()
        found = dated.merge(
            d[KEYS + ["occupied", "available"]], on=KEYS, how="left", validate="m:1"
        )
        for field, subset in [
            ("count reported", found[found.occupied.notna()]),
            ("occupancy ratio defined", found[found.available.gt(0)]),
        ]:
            rows.append(
                dict(
                    sector=category,
                    measure=field,
                    **counts(roster, subset.ods_code),
                    site_days=len(subset),
                    half_hours=subset.observed.sum(),
                    distinct_quarters=subset.quarter_end.nunique(),
                    first_reference_end=subset.quarter_end.min(),
                    last_reference_end=subset.quarter_end.max(),
                    target_dates=subset.day.nunique(),
                    min_age_days=(subset.issue.dt.normalize() - subset.quarter_end).dt.days.min(),
                    max_age_days=(subset.issue.dt.normalize() - subset.quarter_end).dt.days.max(),
                )
            )
    return pd.DataFrame(rows), timeline


def run(new):
    roster = link_roster()
    cases = pd.read_parquet(PANEL / "cases/d01.parquet")
    start = pd.Timestamp("2022-12-07")
    end = cases.day.max()
    matching, study = compare_archives(new, roster, start, end)
    reference = pd.read_parquet(DATA / "interim/kh03_quarterly_2024_26.parquet")
    official = reference[reference.ods_code.isin(roster.ods_code)].copy()
    official["quarter_end"] = official.quarter_end.astype("datetime64[ns]")
    expected = frozenset(official.ods_code)
    for frame in [official, *study.values()]:
        assert all(frozenset(v) == expected for _, v in frame.groupby("quarter_end").ods_code)
    for _, frame in official.groupby("sector"):
        positive = frame[frame.available.gt(0)]
        assert len({frozenset(v) for _, v in positive.groupby("quarter_end").ods_code}) == 1
    clock = chronology(official)
    availability, timeline = asof_coverage(official, clock, roster, cases)
    checks = aggregate_checks(study, official)
    # Counts of distinct providers mapped to the study roster, never site-level occupancy.
    coverage = []
    for (mode, kind), d in study.items():
        if kind == "sector":
            for q, v in d.groupby("quarter_end"):
                coverage.append(
                    dict(
                        source="SENSE",
                        series=mode,
                        quarter_end=q,
                        **counts(roster, v.ods_code),
                        positive_denominator_required=False,
                        denominator_reported=False,
                    )
                )
    for (q, category), d in official.groupby(["quarter_end", "sector"]):
        for positive in (False, True):
            subset = d[d.available.gt(0)] if positive else d
            coverage.append(
                dict(
                    source="NHS England",
                    series="overnight " + category,
                    quarter_end=q,
                    **counts(roster, subset.ods_code),
                    positive_denominator_required=positive,
                    denominator_reported=True,
                )
            )
    OUT.mkdir(exist_ok=True, parents=True)
    for name, frame in {
        "archive": matching,
        "comparisons": checks,
        "vintages": clock,
        "asof": availability,
        "coverage": pd.DataFrame(coverage),
        "issue_timeline": timeline,
    }.items():
        frame.to_csv(
            OUT / f"beds_{name}.csv", index=False, date_format="%Y-%m-%d", float_format="%.8g"
        )
    print(matching.to_string(index=False))
    print(availability.to_string(index=False))
    print(checks.tail(4).to_string(index=False))
    print(clock[["quarter_end", "first_published", "eligible_from"]].to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--new", type=Path, default=Path.home() / "overleaf-inbox/kh03.zip")
    run(cli.parse_args().new.expanduser())

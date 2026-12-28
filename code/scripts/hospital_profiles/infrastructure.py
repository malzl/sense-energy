"""Reproduce the national ERIC context for Main without using the meter cohort."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "code/data/external"
OUT = ROOT / "results/experiments/clinical_review/profiles/infrastructure"
RETURNS = {
    "2023/24": "eric/*2023_24_site_data.csv",
    "2024/25": "eric_2024_25/ERIC_-_2024_25_-_Site_data.csv",
    "2025/26": "eric_2025_26/ERIC - 2025_26 - Site data - v2.csv",
}
ACUTE = ["General acute hospital", "Specialist hospital (acute only)"]
HEAT = "Overheating occurrences triggering a risk assessment (No.)"
DEMAND = "Maximum electrical demand (kW)"
CAPACITY = "Available electrical capacity (kVA)"
RANKS = ["Most", "Second most", "Third most"]
TYPE = " clinically impactful - Incident type (Select)"
TIME = " clinically impactful - Lost clinical time as a result of estates and infrastructure failure (Hrs)"


def numeric(series):
    values = series.astype("string").str.replace(",", "", regex=False)
    return pd.to_numeric(values.replace("Not Applicable", pd.NA), errors="raise")


def annual_return(year):
    (source,) = DATA.glob(RETURNS[year])
    # In 2025/26 field codes differ between the site file and definitions.
    # Select by the published field names on the second header line.
    data = pd.read_csv(source, header=int(year == "2025/26"), dtype=str, encoding="cp1252")
    data.columns = data.columns.str.strip()
    sites = data.loc[data["Site Type"].isin(ACUTE)].set_index("Site Code", verify_integrity=True)
    assert sites.index.notna().all() and set(sites["Site Type"]) == set(ACUTE)
    return sites


def exposure(year, sites):
    demand, capacity = numeric(sites[DEMAND]), numeric(sites[CAPACITY])
    heat = numeric(sites[HEAT])
    assert heat.notna().all() and heat.ge(0).all()
    paired = (demand.gt(0) & capacity.gt(0)).fillna(False)
    # Compare numbers only. No power factor, connection-level match or time of peak.
    kw, kva = demand[paired], capacity[paired]
    return {
        "year": year,
        "acute_sites": len(sites),
        "trusts": sites["Trust Code"].nunique(),
        "overheating_sites": heat.gt(0).sum(),
        "overheating_area_days": heat.sum(),
        "positive_demand_and_capacity": paired.sum(),
        "kw_below_0.90_times_kva": (10 * kw < 9 * kva).sum(),
        "kw_from_0.90_to_1.00_times_kva": ((10 * kw >= 9 * kva) & (kw <= kva)).sum(),
        "kw_above_kva": (kw > kva).sum(),
    }


def disruptions(sites):
    kinds = pd.DataFrame({r: sites[r + TYPE] for r in RANKS})
    hours = pd.DataFrame({r: numeric(sites[r + TIME]) for r in RANKS})
    recorded = kinds.notna() & kinds.ne("Not Applicable")
    assert recorded.equals(hours.notna())
    counts = sites.filter(regex="^Clinical service incidents caused by estates").apply(numeric)
    assert counts.shape[1] == 3
    assert recorded.sum(axis=1).eq(counts.sum(axis=1).clip(upper=3)).all()
    selected = kinds.isin(["Electrical systems", "Power failure"])
    affected = selected.any(axis=1)
    lost = hours.where(selected).sum(axis=1)
    return {
        "year": "2025/26",
        "acute_sites": len(sites),
        "sites_with_ranked_incidents": recorded.any(axis=1).sum(),
        "electrical_or_power_incidents": selected.sum().sum(),
        "electrical_or_power_sites": affected.sum(),
        "trusts_with_affected_sites": sites.loc[affected, "Trust Code"].nunique(),
        "affected_sites_reporting_lost_hours": lost.gt(0).sum(),
        "lost_clinical_hours_for_selected_incidents": lost.sum(),
    }


def verify_workbook(latest):
    # Check the national totals and all pertinent acute records in the separate workbook.
    path = DATA / "eric_2025_26/ERIC - 2025_26 - Report - v2.xlsx"
    columns = [DEMAND, CAPACITY, HEAT] + [r + s for r in RANKS for s in (TYPE, TIME)]
    frame = pd.read_excel(path, sheet_name="Site Level Data", header=13,
                          usecols=["Site Code", "Site Type", *columns], engine="openpyxl")
    assert numeric(frame[HEAT]).sum() == 3484
    assert numeric(frame[DEMAND]).sum() == 736046
    assert numeric(frame[CAPACITY]).sum() == 1237286
    check = frame.loc[frame["Site Type"].isin(ACUTE)].set_index("Site Code", verify_integrity=True)
    assert set(check.index) == set(latest.index)
    for column in columns:
        left, right = latest[column], check.loc[latest.index, column]
        if not column.endswith(TYPE):
            left, right = numeric(left), numeric(right)
        pd.testing.assert_series_equal(left, right, check_dtype=False)


def main():
    years = {y: annual_return(y) for y in RETURNS}
    checks = pd.DataFrame([exposure(y, frame) for y, frame in years.items()])
    latest = years["2025/26"]
    verify_workbook(latest)
    clinical = pd.DataFrame([disruptions(latest)])
    OUT.mkdir(exist_ok=True, parents=True)
    checks.to_csv(OUT / "annual_context.csv", index=False)
    clinical.to_csv(OUT / "clinical_disruption.csv", index=False)
    print(checks.to_string(index=False))
    print(clinical.to_string(index=False))


if __name__ == "__main__":
    main()

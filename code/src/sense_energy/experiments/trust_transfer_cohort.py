"""Aggregate composition and observation coverage of the whole-trust transfer sample.

Registry comparisons use England's 2023/24 ERIC site return. Site type and floor
area use the same ERIC fields throughout. Unlinked sites remain in denominators.
Matched historical/target coverage is descriptive, never an input to enrollment.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import DATA_DIR
from .trust_transfer_data import TransferOrigin, TransferPanel, case_eligibility


def _composition(candidates: pd.DataFrame, scored: pd.Index, eric: pd.DataFrame):
    eric = eric.set_index("site_code", verify_integrity=True)
    national = eric.rename(columns={"trust_code": "trust_id", "trust_type": "organisation_type"})
    site = candidates.join(eric[["gia_m2", "site_type"]])
    site["eric_match"] = site.index.isin(eric.index)
    national["eric_match"] = True
    national["chp"] = national.chp_units.astype("Float64").gt(0)
    groups = {
        "ERIC England 2023/24": national,
        "candidate metered sites": site,
        "original PoC": site[site.in_poc],
        "enrolled": site[site.enrolled],
        "complete eligible target at least once": site.loc[scored],
        "enrolled outside original PoC": site[site.enrolled & ~site.in_poc],
        "excluded at enrollment": site[~site.enrolled],
        "original PoC excluded at enrollment": site[~site.enrolled & site.in_poc],
        "outside both cohorts": site[~site.enrolled & ~site.in_poc],
    }
    overview, strata = [], []
    for label, rows in groups.items():
        area = rows.gia_m2.where(rows.gia_m2.gt(0))
        overview.append(
            {
                "group": label,
                "sites": len(rows),
                "trusts": rows.trust_id.nunique(),
                "regions": rows.commissioning_region.nunique(),
                "matched_eric_sites": int(rows.eric_match.sum()),
                "sites_with_positive_floor_area": int(area.notna().sum()),
                "median_floor_area_m2": area.median() if area.notna().any() else float("nan"),
            }
        )
        attributes = {
            "commissioning_region": rows.commissioning_region.str.removesuffix(
                " COMMISSIONING REGION"
            ),
            "trust_type": rows.organisation_type,
            # Site function reported under a single classification in both populations.
            "site_type_eric_2023_24": rows.site_type.where(rows.eric_match, "no ERIC site match"),
            "chp_eric_2023_24": rows.chp.map({True: "reported present", False: "reported absent"}),
        }
        for name, values in attributes.items():
            values = values.fillna("unknown")
            for category, n in values.value_counts().items():
                strata.append(
                    {
                        "group": label,
                        "attribute": name,
                        "category": category,
                        "sites": int(n),
                        "share_of_group": n / len(rows),
                        "trusts_represented": rows.loc[values.eq(category), "trust_id"].nunique(),
                    }
                )
    return pd.DataFrame(overview), pd.DataFrame(strata)


def selection_tables(panel: TransferPanel, origins: list[TransferOrigin], eric: pd.DataFrame):
    """Compute site composition, eligibility attrition and fixed-roster peak availability."""
    short = case_eligibility(panel, origins, weeks=(2,))
    all_windows = case_eligibility(panel, origins)
    truth = pd.DataFrame(
        [panel.actual.iloc[o.target_pos].notna().all(axis=0) for o in origins],
        index=all_windows.index,
    )
    complete = all_windows & truth
    scored = complete.columns[complete.any(axis=0)]
    flow, composition = _composition(panel.cohort, scored, eric)
    enrolled = panel.cohort.loc[panel.actual.columns]
    availability = []
    for label, sites in {
        "all enrolled": enrolled.index,
        "enrolled in original PoC": enrolled.index[enrolled.in_poc],
        "enrolled outside original PoC": enrolled.index[~enrolled.in_poc],
    }.items():
        availability.append(
            {
                "group": label,
                "sites": len(sites),
                "scheduled_site_days": len(origins) * len(sites),
                "two_week_history_available": int(short[sites].to_numpy().sum()),
                "all_three_histories_available": int(all_windows[sites].to_numpy().sum()),
                "two_week_history_and_complete_target": int(
                    (short[sites] & truth[sites]).to_numpy().sum()
                ),
                "three_histories_and_complete_target": int(complete[sites].to_numpy().sum()),
                "sites_with_complete_eligible_target": int(complete[sites].any(axis=0).sum()),
            }
        )

    trusts = []
    for _, members in enrolled.groupby("trust_id", sort=False):
        sites = members.index
        preissue = all_windows[sites].all(axis=1)
        peak_days = complete[sites].all(axis=1)
        trusts.append(
            {
                "sites": len(sites),
                "scheduled_days": len(origins),
                "all_members_eligible": int(preissue.sum()),
                "complete_peak_days": int(peak_days.sum()),
            }
        )
    trusts = pd.DataFrame(trusts)
    trust_summary = []
    for label, frame in {
        "all trusts": trusts,
        "one enrolled site": trusts[trusts.sites.eq(1)],
        "multiple enrolled sites": trusts[trusts.sites.gt(1)],
    }.items():
        if frame.empty:
            continue
        coverage = frame.complete_peak_days / frame.scheduled_days
        trust_summary.append(
            {
                "group": label,
                "trusts": len(frame),
                "sites": int(frame.sites.sum()),
                "trusts_with_any_peak_day": int(frame.complete_peak_days.gt(0).sum()),
                "scheduled_trust_days": int(frame.scheduled_days.sum()),
                "preissue_all_members_eligible": int(frame.all_members_eligible.sum()),
                "complete_peak_days": int(frame.complete_peak_days.sum()),
                "complete_peak_day_share": frame.complete_peak_days.sum()
                / frame.scheduled_days.sum(),
                "trust_completion_share_min": coverage.min(),
                "trust_completion_share_median": coverage.median(),
                "trust_completion_share_max": coverage.max(),
            }
        )
    return {
        "cohort_flow": flow,
        "cohort_composition": composition,
        "cohort_availability": pd.DataFrame(availability),
        "trust_availability": pd.DataFrame(trust_summary),
    }


def write_selection_tables(
    panel: TransferPanel,
    origins: list[TransferOrigin],
    output_dir: Path,
    *,
    data_dir: Path = DATA_DIR,
) -> dict[str, pd.DataFrame]:
    """Write aggregate-only CSV tables, with explicit denominators for each population."""
    eric = pd.read_parquet(
        data_dir / "interim/eric_2023_24_site.parquet",
        columns=[
            "site_code",
            "trust_code",
            "trust_type",
            "site_type",
            "gia_m2",
            "commissioning_region",
            "chp_units",
        ],
    )
    tables = selection_tables(panel, origins, eric)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    return tables

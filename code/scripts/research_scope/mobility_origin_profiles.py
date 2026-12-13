"""Compare annual origin counts, daily visits and travel-distance bands for 2024.

The output contains destination and destination-pair statistics. Origin labels
are used only in memory to align distributions. No coordinates are required.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from sense_energy.data import mobility

ROOT = Path(__file__).resolve().parents[3]
ORIGIN = "LSOA of origin"
SHORT_BANDS = ["n250", "n500", "n1000", "n2500"]


def load_origin_visits(archive: Path) -> pd.DataFrame:
    """Read the single delivered CSV into memory without unpacking the archive."""
    with ZipFile(archive) as bundle:
        (csv,) = [name for name in bundle.namelist() if name.lower().endswith(".csv")]
        with bundle.open(csv) as stream:
            return pd.read_csv(stream, dtype={"id": str, ORIGIN: str})


def origin_profile_statistics(
    origins: pd.DataFrame, daily_visits: pd.DataFrame, distance_profiles: pd.DataFrame
) -> dict:
    """Summarise the named-origin distributions and compare the previous delivery."""
    if origins[["id", ORIGIN, "visits"]].isna().any().any():
        raise ValueError("Missing destination, origin or count in the origin extract")
    if origins.duplicated(["id", ORIGIN]).any():
        raise ValueError("Repeated destination and origin within the extract")
    if (
        not np.isfinite(origins.visits).all()
        or not (origins.visits.gt(0) & origins.visits.mod(1).eq(0)).all()
    ):
        raise ValueError("Expected positive integer counts in reported origin cells")
    # Zero represents an absent record only in the reported profiles. Its
    # underlying count is unknown and is never reconstructed.
    counts = origins.pivot(index=ORIGIN, columns="id", values="visits").fillna(0).astype("int64")
    if "other" not in counts.index:
        raise ValueError("Expected the delivered pooled 'other' origin")
    named = counts.drop(index="other")
    named_total = named.sum()
    if (named_total == 0).any():
        raise ValueError("A destination has no individually reported origin")
    shares = named.div(named_total)
    all_total = counts.sum()

    daily = daily_visits.loc[pd.to_datetime(daily_visits.date).dt.year.eq(2024)]
    if (
        daily.duplicated(["id", "date"]).any()
        or not (np.isfinite(daily.visits) & daily.visits.ge(0)).all()
    ):
        raise ValueError("Duplicate destination-day or invalid daily visit count")
    totals = daily.groupby("id").visits.agg(["sum", "count"])
    distance = distance_profiles.loc[distance_profiles.profile.eq("travel_distance_m")]
    bands = distance.pivot(index="category", columns="id", values="pct")
    corrected = distance.groupby("id").id_corrected.any()
    if not set(counts.columns).issubset(set(totals.index) & set(bands.columns)):
        raise ValueError("An origin destination is absent from the previous delivery")
    if not np.isfinite(bands).all().all() or (bands < 0).any().any() or (bands.sum() <= 0).any():
        raise ValueError("Expected non-negative finite distance-band percentages")
    band_shares = bands.div(bands.sum())

    destinations = []
    for dest in counts.columns:
        ordered = named.loc[named[dest].gt(0), dest].sort_values(ascending=False)
        num80 = ordered.cumsum().searchsorted(0.8 * named_total[dest]) + 1
        annual = int(totals.loc[dest, "sum"])
        if not annual:
            raise ValueError("Expected positive 2024 visit totals for every origin destination")
        destinations.append(
            {
                "id": dest,
                "origin_visits": int(all_total[dest]),
                "named_origin_visits": int(named_total[dest]),
                "other_pct_of_origin_visits": round(
                    100 * counts.loc["other", dest] / all_total[dest], 3
                ),
                "daily_visits_2024": annual,
                "daily_dates_2024": int(totals.loc[dest, "count"]),
                "origin_total_as_pct_of_daily_total": round(100 * all_total[dest] / annual, 3),
                "named_areas": len(ordered),
                "top10_pct_of_named": round(100 * ordered.head(10).sum() / named_total[dest], 3),
                "top50_pct_of_named": round(100 * ordered.head(50).sum() / named_total[dest], 3),
                "named_areas_to_reach_80pct": int(num80),
                "earlier_four_shortest_distance_bands_pct": round(
                    float(bands.loc[SHORT_BANDS, dest].sum()), 3
                ),
                "earlier_distance_destination_relabelled": bool(corrected[dest]),
            }
        )

    pairwise = []
    for left, right in combinations(counts.columns, 2):
        left_seen, right_seen = named[left].gt(0), named[right].gt(0)
        overlap = np.minimum(shares[left], shares[right]).sum()
        lower_bound = np.minimum(
            named[left] / all_total[left], named[right] / all_total[right]
        ).sum()
        band_overlap = np.minimum(band_shares[left], band_shares[right]).sum()
        pairwise.append(
            {
                "id_1": left,
                "id_2": right,
                "identical_reported_counts_including_other": counts[left].equals(counts[right]),
                "shared_named_areas": int((left_seen & right_seen).sum()),
                "union_named_areas": int((left_seen | right_seen).sum()),
                "overlap_pct_of_named_distributions": round(100 * overlap, 3),
                "overlap_lower_bound_pct_of_all_reported_visits": round(100 * lower_bound, 3),
                "earlier_distance_band_distribution_overlap_pct": round(100 * band_overlap, 3),
            }
        )
    return {
        "attribution": mobility.ATTRIBUTION,
        "year": 2024,
        "reported_origin_rows": len(origins),
        "distinct_named_areas": len(named),
        "definitions": {
            "overlap": "Sum of the smaller of the two shares at each origin. Each destination is normalised by its own total across individually reported origins. The pooled 'other' category is excluded.",
            "lower_bound": "The same minimum-share sum using full origin-extract totals as denominators. This is the overlapping mass demonstrable from named origins, without allocating any of 'other'.",
            "concentration": "Top-k shares and the number of areas to reach 80% use only individually reported origins. They describe concentration across areas, not distance travelled.",
            "distance_bands": "Earlier distance-band overlap uses all ten bins including ntourist, normalised for rounding. The four-shortest-bands percentage sums delivered n250, n500, n1000 and n2500 percentages. The earlier loader flags the fourth destination label as corrected by row order.",
            "totals": "The origin extract and earlier daily delivery use different reported totals. Their ratio is descriptive; the sampling fraction and populations counted are undocumented.",
            "duplicate": "Exact equality covers all individually reported origin counts, the set of origins and the pooled 'other'. It establishes duplication in the delivery only.",
        },
        "destinations": destinations,
        "pairwise": pairwise,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "mobility2.zip")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "code/reports/mobility2/origin_profiles.json"
    )
    args = parser.parse_args()
    summary = origin_profile_statistics(
        load_origin_visits(args.archive), mobility.load_visits(), mobility.load_profiles()
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
